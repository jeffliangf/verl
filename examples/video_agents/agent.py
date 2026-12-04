# Copyright 2026 verl contributors
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""H3 tool and complete-group scoring for synchronous and lookahead V1 training."""

import asyncio
import json
import math
from collections import Counter
from copy import copy
from pathlib import Path
from types import SimpleNamespace

import ray
import transfer_queue as tq
from jsonschema import ValidationError

from verl.experimental.agent_loop.tool_agent_loop import AgentState, ToolAgentLoop
from verl.tools.base_tool import BaseTool
from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse
from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopManagerTQ, AgentLoopWorkerTQBase
from verl.utils.tensordict_utils import get_non_tensor_data

from .config import REFERENCE_FIELDS, judging_protocol, reference_fields
from .h3 import generation_slot
from .h3_request import tool_request
from .image_assets import image_bytes, upright_observation
from .observability import ProviderError, failure_record, record_event, timed_stage
from .routing import OWN_TOOL, WRONG_TOOL, ToolNotAllowed, call_sample, judging_sample
from .routing import kind as routing_kind
from .routing import routing as routing_block
from .storage import item_key, run_lock, write_json
from .streaming_judge import StreamingJudge
from .tournament import (
    NO_CALL_REASON,
    evaluation_judge,
    generate_video,
    load_protocol,
    runtime_protocol,
    score_group,
)

# Decoded tokens kept with an invalid call, so the policy's actual output can be read.
RESPONSE_TAIL_TOKENS = 512
# sol_h3 serves T2V and I2V rows; sol_h3_ref2va serves Ref2VA rows. One executor handles both. A row with a
# routing block (routing.py) offers both, in this order, and allows the ones its attachments permit.
TOOL_NAMES = ("sol_h3", "sol_h3_ref2va")


def log(message: str):
    """One job-log line per notable event; the referenced files hold the details."""
    print(f"video-agents: {message}", flush=True)


class SolH3Tool(BaseTool):
    """Generate one clip using the existing durable H3 worker."""

    def __init__(self, config, tool_schema):
        super().__init__(config, tool_schema)
        self.protocol_path = Path(config["protocol"])
        self.output_dir = Path(config.get("output_dir", self.protocol_path.parent))
        self.protocol = load_protocol(self.protocol_path)
        self.samples = {
            split: {sample["id"]: sample for sample in rows} for split, rows in self.protocol["samples"].items()
        }
        self.slots = asyncio.Semaphore(self.protocol["h3_concurrency_per_worker"])
        self.policy_slots = asyncio.Semaphore(self.protocol["groups_per_worker"] * self.protocol["group_size"])

    def get_openai_tool_schema(self):
        # Bootstrap native tool registration from data, not a second prompt source.
        # H3TerminalLoop supplies the current row's raw schema at render time.
        with Path(self.config["dataset"]).open(encoding="utf-8") as handle:
            row = json.loads(next(line for line in handle if line.strip()))
        return OpenAIFunctionToolSchema.model_validate(row["tools"][0])

    @staticmethod
    def build_request(parameters, schema, *, sample=None):
        """Validate and apply the defaults advertised in this dataset row."""
        return tool_request(parameters, schema, sample=sample)

    async def execute(self, instance_id, parameters, **kwargs):
        agent_data = kwargs["agent_data"]
        # H3TerminalLoop binds one copy per offered tool, with that tool's raw schema and name.
        schema = getattr(self, "raw_schema", None) or agent_data._active_tool_schemas[0]
        tool_name = schema["function"]["name"]
        sample = getattr(self, "bound_sample", None)
        if sample is not None:
            sample = call_sample(sample, tool_name)
        request = await asyncio.to_thread(self.build_request, parameters, schema, sample=sample)
        directory = getattr(self, "bound_video_directory", self.output_dir / "videos" / item_key(instance_id))
        timing_path = getattr(agent_data, "_video_timing_path", directory / "timings.jsonl")
        ref2va = request.get("task") == "ref2va"
        with timed_stage(timing_path, "h3_slot_wait", artifact=str(directory)):
            await self.slots.acquire()
        try:
            try:

                def generate():
                    # Keep the shared slot in the executor thread until its H3
                    # subprocess has exited, including if this coroutine is cancelled.
                    # Ref2VA renders run on their own worker pool, so they hold their own slots.
                    with generation_slot(
                        self.output_dir,
                        self.protocol["h3_max_inflight_ref2va" if ref2va else "h3_max_inflight"],
                        timing_path,
                        process_limit=getattr(self, "process_limit_ref2va" if ref2va else "process_limit", None),
                        pool="ref2va" if ref2va else None,
                    ):
                        return generate_video(directory, self.protocol, request)

                result = await asyncio.to_thread(generate)
            except Exception as exc:
                # The native tool loop catches exceptions. Preserve their class so
                # only service failures can be dropped; code/artifact errors abort.
                result = {
                    "status": "infrastructure_error" if isinstance(exc, ProviderError) else "execution_error",
                    "directory": str(directory),
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                }
                write_json(directory / "failure.json", failure_record(exc, directory=str(directory)))
        finally:
            self.slots.release()
        result["tool"] = tool_name
        agent_data.extra_fields["h3_result"] = result
        return ToolResponse(text=json.dumps({"status": result["status"], "artifact": str(directory)})), None, {}


class H3TerminalLoop(ToolAgentLoop):
    """Use native parsing and token masks, ending immediately after the H3 call."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        client = self.server_manager
        self.stop_reason = None
        self.policy_cache = None
        self.llm_timeout = None

        async def generate(**request):
            output = (
                await self.policy_cache.generate(client, request)
                if self.policy_cache is not None
                else await client.generate(**request)
            )
            self.stop_reason = output.stop_reason
            if output.stop_reason not in {"completed", "length"} or not output.token_ids:
                raise RuntimeError(f"LLM request did not complete: {output.stop_reason}")
            return output

        # Inspect the native client's completion status before parsing its output.
        # An aborted request can contain partial tokens that look like a bad call.
        self.server_manager = SimpleNamespace(generate=generate)

    async def _handle_generating_state(self, agent_data, sampling_params, ignore_termination=False):
        # Admission waits do not spend the active request's stall deadline.
        slots = self.tools[self.tool_name].policy_slots if self.policy_cache is not None else None
        if slots is not None:
            await slots.acquire()
        try:
            return await self._generate_with_deadline(agent_data, sampling_params, ignore_termination)
        finally:
            if slots is not None:
                slots.release()

    async def _generate_with_deadline(self, agent_data, sampling_params, ignore_termination=False):
        timeout = self.llm_timeout or self.tools[self.tool_name].protocol["timeouts"]["llm"]
        agent_data._video_timing_path = self.timing_path
        with timed_stage(self.timing_path, "llm", **self.timing_fields, timeout_seconds=timeout) as timing:
            try:
                result = await asyncio.wait_for(
                    super()._handle_generating_state(agent_data, sampling_params, ignore_termination),
                    timeout=timeout,
                )
            except TimeoutError as exc:
                # The limit sits above the longest turn max_response_length allows,
                # so only a stalled server reaches it; drop that group like any
                # other service failure. Long outputs are scored, never dropped.
                raise ProviderError("llm", f"LLM generation exceeded {timeout}s") from exc
            timing["response_tokens"] = len(agent_data.response_ids)
            return result

    async def _handle_processing_tools_state(self, agent_data):
        calls, reason = agent_data.tool_calls, None
        name = calls[0].name if len(calls) == 1 else None
        if len(calls) != 1:
            reason = f"expected one tool call, got {len(calls)}"
        elif name not in self.tools:
            reason = f"unknown tool {name!r}"
        else:
            try:
                tool = self.tools[name]
                sample = getattr(tool, "bound_sample", None)
                if sample is not None:
                    # A tool the row's attachments rule out is rejected here, before anything renders.
                    sample = call_sample(sample, name)
                await asyncio.to_thread(
                    tool.build_request, json.loads(calls[0].arguments), tool.raw_schema, sample=sample
                )
            except ToolNotAllowed as exc:
                reason = str(exc)
            except ValidationError as exc:
                reason = f"invalid arguments: {exc.message}"
            except (ValueError, TypeError) as exc:
                reason = f"invalid arguments: {exc}"
        if reason:
            agent_data.extra_fields["h3_result"] = {
                "status": "invalid_call",
                "reason": reason[:500],
                **({"tool": name} if name in TOOL_NAMES else {}),
            }
            return AgentState.TERMINATED
        await super()._handle_processing_tools_state(agent_data)
        result = agent_data.extra_fields.get("h3_result", {"status": "missing", "error": "the tool returned nothing"})
        if result["status"] == "succeeded":
            return AgentState.TERMINATED
        message = f"H3 {result.get('error_type', result['status'])}: {result.get('error')}"
        if "directory" in result:
            message += f"; see {result['directory']}/failure.json"
        if result["status"] == "infrastructure_error":
            raise ProviderError("h3", message)
        raise RuntimeError(message)

    async def run(self, sampling_params, **kwargs):
        self.timing_path = Path(kwargs.get("_video_timings", Path(self.config.video_rl.output_dir) / "timings.jsonl"))
        self.timing_fields = {key: kwargs[key] for key in ("uid", "session_id") if key in kwargs}
        schemas = kwargs.get("tools")
        template_kwargs = kwargs.get("chat_template_kwargs")
        names = [schema.get("function", {}).get("name") for schema in schemas] if isinstance(schemas, list) else []
        if (
            not names
            or len(set(names)) != len(names)
            or not set(names) <= set(TOOL_NAMES)
            or not isinstance(template_kwargs, dict)
        ):
            raise ValueError(
                "Each dataset row must supply sol_h3 and/or sol_h3_ref2va, each once, and chat_template_kwargs"
            )
        # The first offered tool's copy carries the shared policy slots and timeouts; every copy shares them.
        self.tool_name = names[0]
        # Tool instances are shared across concurrent rollouts. Keep parser metadata
        # local to this loop, while sharing the executor's semaphore and protocol.
        # One executor serves both tool names; it is registered under the first dataset row's name.
        registered = self.tools.get("sol_h3") or next(iter(self.tools.values()))
        tool = copy(registered)
        tool.output_dir = Path(self.config.video_rl.output_dir)
        tool.protocol = runtime_protocol(tool.protocol, self.config.video_rl)
        # The run-wide H3 slots are lock files in the run directory (NFS). Each agent
        # worker process takes only its share of them; its other renders wait in memory.
        limit = tool.protocol.get("h3_max_inflight")
        rollout = getattr(getattr(self.config, "actor_rollout_ref", None), "rollout", None)
        workers = getattr(getattr(rollout, "agent", None), "num_workers", None)
        if type(limit) is int and type(workers) is int and limit > 0 and workers > 0:
            tool.process_limit = math.ceil(limit / workers)
        limit = tool.protocol.get("h3_max_inflight_ref2va")
        if type(limit) is int and type(workers) is int and limit > 0 and workers > 0:
            tool.process_limit_ref2va = math.ceil(limit / workers)
        self.llm_timeout = tool.protocol["timeouts"]["llm"]
        if kwargs.get("_video_evaluation", False):
            # Held-out turns may decode past the training cap. Training requests keep the
            # server default, rollout.response_length; vLLM still clamps to max_model_len.
            cap = tool.protocol.get("eval_max_response_length")
            if cap is not None:
                self.response_length = cap
                sampling_params = {**sampling_params, "max_tokens": cap}
            self.llm_timeout = tool.protocol.get("eval_llm_timeout") or self.llm_timeout
        if "cohort_step" in kwargs:
            from .policy_cache import PolicyCache

            directory = Path(kwargs["_video_timings"]).parent
            session = int(kwargs["session_id"])
            tool.bound_video_directory = directory / "videos" / str(session)
            self.policy_cache = PolicyCache(
                directory / "policy" / str(session),
                kwargs["behavior_version"],
                {
                    "uid": kwargs["uid"],
                    "session": session,
                    "protocol": tool.protocol["protocol_sha256"],
                    "sample": kwargs["extra_info"],
                    "tools": schemas,
                },
                required=kwargs.get("require_cached_policy", False),
            )
        if tool.protocol.get("tool_contract") == "urn:verl:sol-h3:3":
            info = kwargs["extra_info"]
            tool.bound_sample = tool.samples[info["split"]][info["id"]]
            if tool.bound_sample.get("image"):
                await asyncio.to_thread(image_bytes, tool.bound_sample["image"])
                kwargs["raw_prompt"] = await asyncio.to_thread(upright_observation, kwargs["raw_prompt"])
            elif tool.bound_sample.get("task") == "ref2va":
                kwargs["raw_prompt"] = await asyncio.to_thread(upright_observation, kwargs["raw_prompt"])
            own = OWN_TOOL[tool.bound_sample["task"]]
            if routing_block(tool.bound_sample) is not None:
                if names != list(TOOL_NAMES):
                    raise ValueError("A routing row must offer both tools, sol_h3 first")
            elif names != [own]:
                raise ValueError(f"{tool.bound_sample['task']} rows without a routing block must offer only {own}")
        elif len(names) != 1:
            raise ValueError("Only routing rows may offer both tools")
        # One executor copy per offered tool, each with that tool's raw schema: execute() and the call checks use
        # the called tool's own schema and the sample in its form.
        self.tools = {}
        for schema in schemas:
            instance = copy(tool)
            instance.tool_schema = OpenAIFunctionToolSchema.model_validate(schema)
            instance.name = schema["function"]["name"]
            instance.raw_schema = schema
            self.tools[instance.name] = instance
        # Render the raw schema so JSON Schema fields such as maxLength survive
        # the native parser's narrower Pydantic model.
        self.tool_schemas = schemas
        self.apply_chat_template_kwargs = dict(template_kwargs)
        self.continuous_token_builder.chat_template_kwargs = self.apply_chat_template_kwargs
        output = await super().run(sampling_params, **kwargs)
        if not output.response_ids:
            raise RuntimeError("The LLM server returned no tokens")
        reason = NO_CALL_REASON + (" before the length limit" if self.stop_reason == "length" else "")
        result = output.extra_fields.setdefault("h3_result", {"status": "invalid_call", "reason": reason})
        if result["status"] == "invalid_call":
            result["response_tail"] = self.tokenizer.decode(output.response_ids[-RESPONSE_TAIL_TOKENS:])
        record_event(self.timing_path, "tool_call", "completed", **self.timing_fields, status=result["status"])
        return output


class TournamentWorker(AgentLoopWorkerTQBase):
    """Score all siblings before the native worker publishes their trajectories."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.protocol_path = Path(self.config.video_rl.protocol)
        self.output_dir = Path(self.config.video_rl.output_dir)
        self.protocol = runtime_protocol(load_protocol(self.protocol_path), self.config.video_rl)
        self.samples = {
            split: {sample["id"]: sample for sample in self.protocol["samples"][split]} for split in ("train", "val")
        }
        self.group_slots = asyncio.Semaphore(self.protocol["groups_per_worker"])
        self.cohort_groups, self.cohort_outcomes = set(), {}
        if self.config.video_rl.get("async_lookahead", False):
            capacity = math.ceil(
                2 * self.config.data.train_batch_size / self.config.actor_rollout_ref.rollout.agent.num_workers
            )
            self.group_slots = asyncio.Semaphore(capacity)
        self.eval_group_slots = asyncio.Semaphore(
            self.protocol.get("eval_groups_per_worker") or self.protocol["groups_per_worker"]
        )

    async def _agent_loop_postprocess(self, output, validate, **kwargs):
        # Native _run_agent_loop still supplies templates, parsing, tokens and masks.
        # Delay the native TQ publication until the complete tournament is scored.
        return output

    def reward_metadata(self, output):
        """Optional episode accounting; never changes the video-quality reward."""
        return {}

    async def generate_sequences(self, batch):
        """Return one record per prompt group: its rewards, or why it was dropped."""
        cohort = "cohort_step" in batch
        if cohort:
            uids = set(batch["uid"])
            if self.cohort_groups & uids:
                raise ValueError("A cohort group was dispatched twice")
            self.cohort_groups.update(uids)
        before = set(self.background_tasks)
        await super().generate_sequences(batch)
        tasks = list(self.background_tasks - before)
        if cohort:
            for task in tasks:
                task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
            return None
        # Sync training must observe infrastructure failures before sampling the
        # queue. The native fire-and-forget worker otherwise marks failed groups
        # sampleable, and the trainer may pad their missing trajectories.
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result
        return results

    async def cohort_status(self, uids, *, release=False):
        result = {}
        for uid in self.cohort_groups.intersection(uids):
            directory = self.output_dir / "train/groups" / item_key(uid)
            record = self.cohort_outcomes.get(uid)
            result[uid] = {
                "record": record,
                "policy_ready": record is not None
                or all(
                    (directory / "policy" / str(i) / "response.json").exists()
                    for i in range(self.protocol["group_size"])
                ),
            }
            if release:
                if record is None:
                    raise RuntimeError("Cannot release a live cohort group")
                self.cohort_outcomes.pop(uid)
                self.cohort_groups.remove(uid)
        return result

    async def _run_prompt(self, prompt, sampling_params, trajectory, trace=False):
        partition = "val" if trajectory["validate"] else "train"
        step = int(prompt["global_steps"])
        directory = self.output_dir / partition / f"step_{step}" / item_key(prompt["uid"])
        cohort = "cohort_step" in prompt
        if cohort:
            directory = self.output_dir / "train/groups" / item_key(prompt["uid"])
        slots = self.eval_group_slots if trajectory["validate"] else self.group_slots
        with timed_stage(directory / "timings.jsonl", "group_slot_wait"):
            await slots.acquire()
        try:
            # Run-level index: one start/end pair per group, pointing at its files.
            # An unmatched start marks a group that was in flight when the job stopped.
            with timed_stage(
                self.output_dir / "timings.jsonl",
                "group",
                partition=partition,
                policy_step=step,
                uid=prompt["uid"],
                sample_id=prompt["extra_info"]["id"],
                directory=str(directory),
            ) as timing:
                if cohort:
                    with run_lock(directory / "owner"):
                        record = await self._run_group(prompt, sampling_params, trajectory, trace, directory)
                    self.cohort_outcomes[prompt["uid"]] = record
                else:
                    record = await self._run_group(prompt, sampling_params, trajectory, trace, directory)
                if record["dropped"]:
                    timing.update(status="dropped", failure_stage=record["stage"], error_type=record["type"])
                else:
                    timing["scores"] = [reward["score"] for reward in record["rewards"]]
                return record
        except BaseException as exc:
            if cohort:
                self.cohort_outcomes[prompt["uid"]] = {"fatal": type(exc).__name__, "error": str(exc)}
            raise
        finally:
            slots.release()

    async def _run_group(self, prompt, sampling_params, trajectory, trace, directory):
        uid, validate = prompt["uid"], trajectory["validate"]
        partition = "val" if validate else "train"
        expected_n = 1 if validate else self.protocol["group_size"]
        n = prompt.pop("__rollout_n__", expected_n)
        if n != expected_n or not prompt.pop("__do_sample__", True):
            raise ValueError(
                f"Use {expected_n} sampled rollouts for this {'validation' if validate else 'training'} group"
            )
        sample = self.samples[partition][prompt["extra_info"]["id"]]
        # The judge sees the sample in its rubric's form (routing.judging_sample); records keep the row's own task.
        judged = judging_sample(sample)
        routed = routing_block(sample) is not None
        task_fields = (
            {"task": sample["task"], "source": sample["source"], "kind": routing_kind(sample)}
            if "task" in sample
            else {}
        )
        protocol = judging_protocol(self.protocol, validate=validate)
        await tq.async_kv_put(key=uid, partition_id=partition, tag={"status": "running"})
        stream = None
        try:
            cached_judge = "cohort_step" in prompt and (directory / "rewards.json").exists()
            if not cached_judge and (
                self.protocol.get("judge_streaming", False)
                or (validate and protocol.get("eval_repair", {}).get("enabled", False))
            ):
                stream = StreamingJudge(directory, protocol, judged, validate=validate)
                await stream.start()

            async def rollout(i):
                output = await self._run_agent_loop(
                    sampling_params,
                    trajectory=trajectory,
                    trace=trace,
                    session_id=i,
                    _video_timings=str(directory / "timings.jsonl"),
                    _video_evaluation=validate,
                    **prompt,
                )
                if stream is not None:
                    stream.offer(i, output.extra_fields["h3_result"])
                return output

            results = await asyncio.gather(*(rollout(i) for i in range(n)), return_exceptions=True)
            # Settle every sibling, and never let a provider error hide a code,
            # artifact, or cancellation error from another sibling.
            errors = [result for result in results if isinstance(result, BaseException)]
            for error in errors:
                if not isinstance(error, ProviderError):
                    raise error
            if errors:
                raise errors[0]
            if stream is not None:
                await stream.finish()
            write_json(
                directory / "trajectories.json",
                {
                    "uid": uid,
                    "policy_step": int(prompt["global_steps"]),
                    "sample_id": sample["id"],
                    "rollouts": [
                        {
                            "prompt_ids": output.prompt_ids,
                            "response_ids": output.response_ids,
                            "response_logprobs": output.response_logprobs,
                            "response_mask": output.response_mask,
                            "h3_result": output.extra_fields["h3_result"],
                            **({"episode": output.extra_fields["episode"]} if "episode" in output.extra_fields else {}),
                        }
                        for output in results
                    ],
                },
            )
            rewards = await asyncio.to_thread(
                score_group,
                directory,
                protocol,
                judged,
                [output.extra_fields["h3_result"] for output in results],
                validate=validate,
                **({"streamed": True} if stream is not None or cached_judge else {}),
            )
            for i, (output, reward) in enumerate(zip(results, rewards, strict=True)):
                reward.update(self.reward_metadata(output))
                if routed:
                    reward.update(routing_metadata(output))
                output.reward_score = reward["score"]
                output.extra_fields["reward_extra_info"] = reward
                await super()._agent_loop_postprocess(output, validate, session_id=i, **prompt)
            await tq.async_kv_put(key=uid, partition_id=partition, tag={"status": "finished"})
            return {
                "dropped": False,
                "uid": uid,
                "sample_id": sample["id"],
                "rewards": rewards,
                **task_fields,
            }
        except BaseException as exc:
            # A held-out prompt that cannot be scored for any reason is excluded
            # and reported in eval-summary.json; evaluation never stops training.
            drop = isinstance(exc, Exception) and (
                validate
                or (isinstance(exc, ProviderError) and self.config.trainer.v1.sampler.sync_refill_failed_groups)
            )
            failure = failure_record(
                exc,
                dropped=bool(drop),
                validate=validate,
                uid=uid,
                sample_id=sample["id"],
                policy_step=int(prompt["global_steps"]),
                **task_fields,
            )
            write_json(directory / "failure.json", failure)
            log(
                f"{partition} step {failure['policy_step']} {sample['id']} {'dropped' if drop else 'failed'} "
                f"at {failure['stage']}: {failure['type']}: {failure['error'][:300]} "
                f"(see {directory / 'failure.json'})"
            )
            await tq.async_kv_put(key=uid, partition_id=partition, tag={"status": "failure"})
            if drop:
                # No trajectory or reward is published. Native sync refill replaces
                # a training group, preserving the four-candidate GRPO objective;
                # the validation sampler skips a failed group without refill.
                return failure
            raise
        finally:
            if stream is not None:
                await stream.close()


class TournamentManager(AgentLoopManagerTQ):
    """Keep native worker dispatch and enforce complete-group rewards."""

    worker_class = TournamentWorker

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.config.trainer.use_v1 or self.config.trainer.v1.trainer_mode not in {"sync", "colocate_async"}:
            raise ValueError("H3 tournaments require synchronous V1 or the video cohort trainer")
        if self.config.trainer.v1.trainer_mode != "sync" and (
            self.config.trainer.v1.get("trainer_class") != "examples.video_agents.cohort_trainer.VideoCohortTrainer"
        ):
            raise ValueError("Async H3 tournaments require VideoCohortTrainer")
        protocol = load_protocol(Path(self.config.video_rl.protocol))
        group_size = protocol["group_size"]
        self.reference_fields = reference_fields(protocol)
        self.reference_fields_by_task = protocol.get("reference_fields_by_task")
        eval_judge = evaluation_judge(protocol, self.config.video_rl)
        self.eval_judge_model = eval_judge["judge_model"]
        self.eval_judge_video_resolution = eval_judge.get("video_resolution")
        self.reference_notes = protocol.get("reference_notes", [])
        if self.rollout_config.n != group_size or self.rollout_config.val_kwargs.n != 1:
            raise ValueError(f"Use rollout.n={group_size} and rollout.val_kwargs.n=1")
        if self.config.video_rl.max_dropped_groups_per_step < 1:
            raise ValueError("video_rl.max_dropped_groups_per_step must be positive")
        self.reward_loop_worker_handles = None
        self.agent_loop_workers_class = ray.remote(self.worker_class)
        self._drop_step, self._dropped_groups = None, 0
        self._eval_step, self._eval_records = None, []

    def generate_sequences(self, prompts):
        """Use native dispatch and bound replacement work during a service outage."""
        if "cohort_step" in prompts:
            chunks = prompts.chunk(min(len(prompts), len(self.agent_loop_workers)))
            offset = getattr(self, "_cohort_dispatch_cursor", 0)
            workers = self.agent_loop_workers[offset:] + self.agent_loop_workers[:offset]
            ray.get([worker.generate_sequences.remote(chunk) for worker, chunk in zip(workers, chunks, strict=False)])
            self._cohort_dispatch_cursor = (offset + len(prompts)) % len(workers)
            return
        step = int(get_non_tensor_data(prompts, "global_steps", 0))
        validate = bool(get_non_tensor_data(prompts, "validate", False))
        partition = "val" if validate else "train"
        if self._drop_step != step:
            self._drop_step, self._dropped_groups = step, 0
        timings = Path(self.config.video_rl.output_dir) / "timings.jsonl"
        with timed_stage(timings, "dispatch", policy_step=step, validate=validate, prompts=len(prompts)) as timing:
            if validate:
                # Ordered task cohorts must reach every worker; otherwise faster
                # T2V chunks finish while those workers cannot help the I2V chunks.
                workers = min(len(prompts), len(self.agent_loop_workers))
                chunks = [prompts[index::workers] for index in range(workers)]
            else:
                chunks = prompts.chunk(len(self.agent_loop_workers))
            results = ray.get(
                [
                    worker.generate_sequences.remote(chunk)
                    for worker, chunk in zip(self.agent_loop_workers, chunks, strict=False)
                ]
            )
            records = [record for result in results for record in result]
            dropped = Counter(record["stage"] for record in records if record["dropped"])
            timing["dropped"] = dict(dropped)
            if not validate:
                self._dropped_groups += dropped.total()
                timing["total_dropped_groups"] = self._dropped_groups
        log(
            f"{partition} step {step}: {len(records) - dropped.total()}/{len(records)} groups scored"
            + (f"; dropped by stage {dict(dropped)} (see failure.json in each group)" if dropped else "")
        )
        if validate:
            self._record_evaluation(step, records)
            return
        limit = self.config.video_rl.max_dropped_groups_per_step
        if self._dropped_groups > limit:
            raise RuntimeError(
                f"Service failures exceeded {limit} dropped groups at step {step}; "
                "stopping before an optimizer update. Inspect failure.json and timings.jsonl."
            )
        self._check_judge_coverage(step, records)

    def cohort_status(self, uids, *, release=False):
        snapshots = ray.get([worker.cohort_status.remote(uids, release=release) for worker in self.agent_loop_workers])
        result = {}
        for snapshot in snapshots:
            if result.keys() & snapshot.keys():
                raise RuntimeError("Cohort UID belongs to multiple workers")
            result.update(snapshot)
        if set(result) != set(uids):
            raise RuntimeError("Cohort admission lost a group")
        for value in result.values():
            if value["record"] and "fatal" in value["record"]:
                raise RuntimeError(f"Asynchronous group failed: {value['record']}")
        return result

    def _check_judge_coverage(self, step, records):
        """Bound synthetic judgments over the completed batch, including refill dispatches."""
        if getattr(self, "_judge_step", None) != step:
            self._judge_step = step
            self._judge_groups = self._judge_comparisons = self._judge_fallbacks = 0
            self._task_records = []
        self._task_records.extend(records)
        for record in records:
            if not record["dropped"]:
                # Each of the four trajectory rewards repeats these group totals.
                reward = record["rewards"][0]
                self._judge_groups += 1
                self._judge_comparisons += reward["judge_comparisons"]
                self._judge_fallbacks += reward.get("judge_fallback_comparisons", 0)
        fraction = self._judge_fallbacks / self._judge_comparisons if self._judge_comparisons else 0.0
        if any("task" in record for record in self._task_records):
            write_json(
                Path(self.config.video_rl.output_dir) / "train" / f"step_{step}" / "task-summary.json",
                training_task_summary(self._task_records),
            )
        record_event(
            Path(self.config.video_rl.output_dir) / "timings.jsonl",
            "judge_coverage",
            "summarized",
            policy_step=step,
            groups=self._judge_groups,
            comparisons=self._judge_comparisons,
            fallbacks=self._judge_fallbacks,
            fallback_fraction=fraction,
        )
        limit = self.config.video_rl.get("max_judge_fallback_fraction", 0.75)
        if self._judge_groups >= self.config.data.train_batch_size and fraction > limit:
            raise RuntimeError(
                f"Gemini fallback fraction {fraction:.1%} exceeded {limit:.1%} at step {step}; "
                "stopping before an optimizer update. Inspect judge/fallbacks-*.json and timings.jsonl."
            )

    def _record_evaluation(self, step, records):
        """Summarize held-out prompts; unscorable ones are excluded, never fatal."""
        if self._eval_step != step:
            self._eval_step, self._eval_records = step, []
        self._eval_records.extend(records)
        output_dir = Path(self.config.video_rl.output_dir)
        path = output_dir / "val" / f"step_{step}" / "eval-summary.json"
        summary = evaluation_summary(
            step,
            self._eval_records,
            self.config.video_rl.min_valid_eval_fraction,
            fields=getattr(self, "reference_fields", REFERENCE_FIELDS),
            fields_by_task=getattr(self, "reference_fields_by_task", None),
        )
        if hasattr(self, "eval_judge_model"):
            summary["judge_model"] = self.eval_judge_model
        if getattr(self, "eval_judge_video_resolution", None):
            summary["judge_video_resolution"] = self.eval_judge_video_resolution
        if getattr(self, "reference_notes", None):
            summary["reference_notes"] = self.reference_notes
        write_json(path, summary)
        for task, report in summary.get("by_task", {}).items():
            write_json(
                path.with_name(f"eval-summary-{task}.json"),
                {
                    **report,
                    "judge_model": summary.get("judge_model"),
                    "reference_notes": [n for n in summary.get("reference_notes", []) if n["task"] == task],
                },
            )
        record_event(
            output_dir / "timings.jsonl",
            "evaluation",
            "summarized",
            policy_step=step,
            **{key: summary[key] for key in ("prompts", "valid", "dropped", "degraded")},
        )
        log(
            f"val step {step}: score {summary['score']} over {summary['valid']}/{summary['prompts']} valid prompts"
            f"{' (degraded)' if summary['degraded'] else ''}; see {path}"
        )
        if records and all(record["dropped"] for record in records):
            # The native validation loop cannot report an empty batch; this is an outage.
            raise RuntimeError(f"Every held-out prompt in the batch failed at step {step}; inspect {path}")


def training_task_summary(records):
    """Report task coverage without modifying rewards or group-relative advantages."""
    result = {}
    for task in sorted({r["task"] for r in records if "task" in r}):
        groups = [r for r in records if r.get("task") == task]
        rewards = [reward for r in groups if not r["dropped"] for reward in r["rewards"]]
        scored = [r["rewards"][0] for r in groups if not r["dropped"]]
        comparisons = sum(r["judge_comparisons"] for r in scored)
        fallbacks = sum(r.get("judge_fallback_comparisons", 0) for r in scored)
        result[task] = {
            "groups": len(groups),
            "dropped": sum(r["dropped"] for r in groups),
            "score": sum(r["score"] for r in rewards) / len(rewards) if rewards else None,
            "valid_call_fraction": sum(r["valid_call"] for r in rewards) / len(rewards) if rewards else None,
            "judge_comparisons": comparisons,
            "judge_fallbacks": fallbacks,
            "judge_coverage": 1 - fallbacks / comparisons if comparisons else None,
        }
        if any("called_sol_h3" in r for r in rewards):
            result[task]["tool_calls"] = tool_counts(rewards)
            kinds = sorted({r["kind"] for r in groups if "kind" in r})
            result[task]["tool_calls_by_kind"] = {
                name: tool_counts(
                    [reward for r in groups if r.get("kind") == name and not r["dropped"] for reward in r["rewards"]]
                )
                for name in kinds
            }
    return result


def routing_metadata(output):
    """Episode accounting on routing rows; never changes the video-quality reward.

    Which tool the turn called (none for a turn without a call) and whether it named a tool the row does not allow.
    Every routing row's trajectory carries the same keys, so the trainer logs their batch means."""
    result = output.extra_fields.get("h3_result") or {}
    tool = result.get("tool")
    return {
        "called_sol_h3": float(tool == "sol_h3"),
        "called_sol_h3_ref2va": float(tool == "sol_h3_ref2va"),
        "wrong_tool": float(str(result.get("reason", "")).startswith(WRONG_TOOL)),
    }


def tool_counts(rewards):
    """Turns per called tool, turns without a call, and calls to a tool the row does not allow."""
    return {
        "turns": len(rewards),
        "sol_h3": int(sum(r.get("called_sol_h3", 0) for r in rewards)),
        "sol_h3_ref2va": int(sum(r.get("called_sol_h3_ref2va", 0) for r in rewards)),
        "wrong_tool": int(sum(r.get("wrong_tool", 0) for r in rewards)),
    }


def evaluation_summary(
    step: int, records: list[dict], min_valid_fraction: float, *, fields=REFERENCE_FIELDS, fields_by_task=None
) -> dict:
    """Valid-only held-out means; invalid policy calls stay in the denominator as 0.

    A reference mean covers the prompts judged against that reference; a task may use fewer references.
    Task reports also break results down by data source.
    """
    valid = [record["rewards"][0] for record in records if not record["dropped"]]
    fraction = len(valid) / len(records) if records else 0.0

    def mean(key):
        values = [reward[key] for reward in valid if key in reward]
        return sum(values) / len(values) if values else None

    summary = {
        "policy_step": step,
        "prompts": len(records),
        "valid": len(valid),
        "dropped": len(records) - len(valid),
        "valid_fraction": fraction,
        "degraded": fraction < min_valid_fraction,
        "score": mean("score"),
        **{f"vs_{reference}": mean(f"vs_{reference}") for reference in fields},
        "invalid_calls": sum(reward["valid_call"] == 0 for reward in valid),
        **({"tool_calls": tool_counts(valid)} if any("called_sol_h3" in reward for reward in valid) else {}),
        "dropped_examples": sorted(
            (
                {
                    "sample_id": record["sample_id"],
                    "stage": record["stage"],
                    "type": record["type"],
                    "error": record["error"][:500],
                }
                for record in records
                if record["dropped"]
            ),
            key=lambda row: row["sample_id"],
        ),
    }
    if any("task" in record for record in records):
        summary["by_task"] = {
            task: evaluation_summary(
                step,
                [{k: v for k, v in r.items() if k != "task"} for r in records if r.get("task") == task],
                min_valid_fraction,
                fields=tuple((fields_by_task or {}).get(task, fields)),
            )
            for task in sorted({r["task"] for r in records if "task" in r})
        }
        summary["degraded"] |= any(r["degraded"] for r in summary["by_task"].values())
        scores = [r["score"] for r in summary["by_task"].values()]
        summary["task_macro_score"] = sum(scores) / len(scores) if all(s is not None for s in scores) else None
    elif any("source" in record for record in records):
        # Informational only: selection and degradation use the task totals.
        summary["by_source"] = {
            source: evaluation_summary(
                step,
                [{k: v for k, v in r.items() if k != "source"} for r in records if r.get("source") == source],
                min_valid_fraction,
                fields=fields,
            )
            for source in sorted({r["source"] for r in records if "source" in r})
        }
    return summary
