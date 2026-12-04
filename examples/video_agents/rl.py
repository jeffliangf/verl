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
"""Prepare, train, or evaluate the same tool-calling policy; execution is opt-in."""

import argparse
import json
import os
import shlex
import subprocess
import sys
from copy import deepcopy
from hashlib import sha256
from math import isfinite
from pathlib import Path

from . import h3
from .config import (
    DEFAULT_DATASET,
    DEFAULT_EVAL_REPO,
    DEFAULT_REFERENCES,
    DEFAULT_SYSTEM_PROMPT,
    JUDGE_SETTINGS,
    ROOT,
    reference_fields,
    sample_reference_fields,
)
from .dataset import load_samples, reference_inventory
from .h3_deadlines import phase_budgets, worker_timeout
from .judge import EXTERNAL_FILES
from .observability import summarize_timings
from .storage import (
    atomic_text,
    file_sha256,
    fingerprint,
    freeze_json,
    load_external,
    read_json,
    read_jsonl,
    run_lock,
    write_json,
)
from .tournament import GROUP_SIZE, evaluation_judge, load_protocol, runtime_protocol, validate_group_size

CONFIG_DIR = Path(__file__).with_name("configs")
DEFAULT_DATA_DIR = ROOT / "data/prompt_rewrite_rl"
GENERATION_INSTRUCTION = Path(__file__).with_name("generation_instruction.txt").read_text().strip()
# One complete batch of lookahead on the shared GPUs (see async_lookahead.rst).
# The inspection launcher uses the same settings.
LOOKAHEAD_OVERRIDES = (
    "video_rl.async_lookahead=true",
    "video_rl.judge_streaming=true",
    "video_rl.judge_background_cleanup=true",
    "trainer.v1.trainer_mode=colocate_async",
    "trainer.v1.trainer_class=examples.video_agents.cohort_trainer.VideoCohortTrainer",
    "algorithm.rollout_correction.rollout_is=token",
    "algorithm.rollout_correction.bypass_mode=false",
)


def local_path(value) -> Path:
    """Resolve all example paths relative to the checkout."""
    path = Path(value).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def prompt_rows(path: Path) -> list[dict]:
    """Keep only prompt metadata; teacher rewrites are not training inputs."""
    result, ids = [], set()
    for row in read_jsonl(path):
        if any(not isinstance(row.get(k), str) or not row[k].strip() for k in ("id", "prompt")):
            raise ValueError("Every RL row needs a nonempty id and prompt")
        if row["id"] in ids:
            raise ValueError(f"Duplicate RL ID: {row['id']}")
        source = row.get("source", "unknown")
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f"Invalid data source: {row['id']}")
        ids.add(row["id"])
        result.append({"id": row["id"], "prompt": row["prompt"], "source": source})
    if not result:
        raise ValueError("The RL training dataset is empty")
    return result


def dataset_records(samples: list[dict], split: str, tools) -> list[dict]:
    """Materialize complete model inputs; rollout consumes these saved fields verbatim.

    ``tools`` is the row tool list, or for the joint run {"paired": sol_h3, "ref2va": sol_h3_ref2va}: T2V/I2V rows
    keep sol_h3 and Ref2VA rows get only sol_h3_ref2va. Joint rows all carry a ``videos`` list (empty for T2V/I2V)
    so the dataset's columns are typed the same way.
    """
    from .mixed_data import OBSERVATION_MAX_PIXELS, observation

    joint = isinstance(tools, dict)
    records = []
    for index, sample in enumerate(samples):
        mixed = "task" in sample
        row_tools = (tools["ref2va"] if sample.get("task") == "ref2va" else tools["paired"]) if joint else tools
        record = {
            "data_source": sample["source"],
            "agent_name": "h3_terminal",
            "prompt": [
                {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": observation(sample) if mixed else GENERATION_INSTRUCTION.format(prompt=sample["prompt"]),
                },
            ],
            "tools": deepcopy([row_tools] if joint else row_tools),
            "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "xhigh"},
            "reward_model": {"style": "rule", "ground_truth": ""},
            "extra_info": {"id": sample["id"], "index": index, "split": split},
        }
        if mixed:
            record["data_source"] = sample["task"] + "/" + sample["source"]
            record["extra_info"]["task"] = sample["task"]
            record["images"] = (
                [{"image": sample["image"]["path"], "max_pixels": OBSERVATION_MAX_PIXELS}] if sample["image"] else []
            )
            if sample["task"] == "ref2va":
                record["images"] = deepcopy(sample["observation"]["images"])
                record["videos"] = deepcopy(sample["observation"]["videos"])
            elif joint:
                record["videos"] = []
        records.append(record)
    return records


def tool_config(directory: Path, train_file: Path) -> dict:
    """Register the executable; its model-facing schema comes from the dataset."""
    return {
        "tools": [
            {
                "class_name": "examples.video_agents.agent.SolH3Tool",
                "config": {
                    "type": "native",
                    "protocol": str(directory / "protocol.json"),
                    "dataset": str(train_file),
                },
            }
        ]
    }


def prepare(args) -> dict:
    """Freeze data, tool schema, evaluation references, and provider settings offline."""
    group_size = validate_group_size(args.group_size)
    train_file, val_file = local_path(args.train_file), local_path(args.eval_dataset)
    references, repo = local_path(args.references), local_path(args.eval_repo)
    train, validation = prompt_rows(train_file), load_samples(val_file)
    if {r["id"] for r in train} & {r["id"] for r in validation} or {r["prompt"].strip() for r in train} & {
        r["prompt"].strip() for r in validation
    }:
        raise ValueError("Train/evaluation overlap by ID or prompt")
    if not isfinite(args.poll_interval) or args.poll_interval <= 0:
        raise ValueError("Polling interval must be positive and finite")
    if min(args.groups_per_worker, args.h3_concurrency_per_worker) < 1:
        raise ValueError("Worker concurrency must be positive")
    dependencies = {relative: file_sha256(repo / relative) for relative in EXTERNAL_FILES}
    rubric = load_external(repo / "scripts/build_pairwise_manifest.py")
    if rubric.INSTRUCTIONS_VERSION != JUDGE_SETTINGS["instructions_version"]:
        raise ValueError("Expected the existing v4 Gemini rubric")
    val, profile = reference_inventory(validation, references, load_external(repo / "bestofn/normalize.py").probe)
    protocol = {
        "schema_version": 2,
        "task": "h3_tournament",
        "group_size": group_size,
        "samples": {"train": train, "val": val},
        "source_files": {str(path): file_sha256(path) for path in (train_file, val_file, references / "manifest.json")},
        "reference_manifest": str(references / "manifest.json"),
        "media_profile": profile,
        "judge": JUDGE_SETTINGS,
        "rubric": rubric.INSTRUCTIONS,
        "eval_repo": str(repo),
        "dependencies": dependencies,
        "poll_interval": args.poll_interval,
        "groups_per_worker": args.groups_per_worker,
        "h3_concurrency_per_worker": args.h3_concurrency_per_worker,
    }
    protocol.update(
        h3.configuration(args.h3_endpoints, profile, read_json(references / "manifest.json"), args.h3_token_file)
    )
    # Policy-controlled arguments and their defaults live in the dataset. Keep
    # only fixed service settings here; reference_h3 retains the reference seed/duration.
    for key in ("duration", "seed"):
        protocol["h3"].pop(key)
    schema = read_json(CONFIG_DIR / "sol_h3_tool.json")
    return save_prepared(args, protocol, schema)


def save_prepared(args, protocol, schema):
    """Persist immutable native datasets and tools for either protocol version."""
    directory, data_dir = local_path(args.run_dir), local_path(args.data_dir)
    tools = schema if isinstance(schema, dict) and "function" not in schema else [schema]
    records = {split: dataset_records(protocol["samples"][split], split, tools) for split in ("train", "val")}
    contents = {
        split: "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows) for split, rows in records.items()
    }
    protocol["datasets"] = {
        split: {"path": str(data_dir / f"{split}.jsonl"), "sha256": sha256(content.encode()).hexdigest()}
        for split, content in contents.items()
    }
    with run_lock(directory):
        for split, content in contents.items():
            path = data_dir / f"{split}.jsonl"
            if path.exists() and path.read_text() != content:
                raise ValueError(f"Prepared dataset changed: {path}")
        freeze_json(directory / "protocol.json", protocol)
        freeze_json(directory / "protocol-sha256.json", fingerprint(protocol))
        for split, content in contents.items():
            path = data_dir / f"{split}.jsonl"
            atomic_text(path, content)
            write_json(data_dir / f"{split}.preview.json", records[split][0])
        freeze_json(directory / "tools.json", tool_config(directory, data_dir / "train.jsonl"))
    return {
        "run_dir": str(directory),
        "data_dir": str(data_dir),
        "train_prompts": len(protocol["samples"]["train"]),
        "eval_prompts": len(protocol["samples"]["val"]),
        "network_requests": 0,
    }


def multimodal_limits(protocol):
    """The most images and videos any frozen observation shows the policy."""
    images = videos = 0
    for samples in protocol["samples"].values():
        for sample in samples:
            observation = sample.get("observation") or {}
            images = max(images, len(observation.get("images", [])) or int(bool(sample.get("image"))))
            videos = max(videos, len(observation.get("videos", [])))
    return images, videos


def sample_overrides(protocol):
    """Image and dataset settings implied by the frozen samples, shared by every launcher."""
    images, videos = multimodal_limits(protocol)
    mixed = protocol.get("tool_contract") == "urn:verl:sol-h3:3"
    return [
        *([f"actor_rollout_ref.rollout.engine_kwargs.vllm.limit_mm_per_prompt.image={images}"] if images else []),
        *([f"actor_rollout_ref.rollout.engine_kwargs.vllm.limit_mm_per_prompt.video={videos}"] if videos else []),
        *(
            [
                "data.custom_cls.path=pkg://examples.video_agents.native_dataset",
                "data.custom_cls.name=VideoRLDataset",
            ]
            if mixed
            else []
        ),
    ]


def check_sample_settings(protocol, config):
    """Reject launch overrides that would hide first frames from the policy."""
    images, videos = multimodal_limits(protocol)
    limits = config.actor_rollout_ref.rollout.engine_kwargs.vllm.limit_mm_per_prompt
    if images and limits.get("image", 0) < images:
        raise ValueError(f"These samples require vLLM limit_mm_per_prompt.image >= {images}")
    if videos and limits.get("video", 0) < videos:
        raise ValueError(f"These samples require vLLM limit_mm_per_prompt.video >= {videos}")
    if protocol.get("tool_contract") == "urn:verl:sol-h3:3" and (
        config.data.custom_cls.path != "pkg://examples.video_agents.native_dataset"
        or config.data.custom_cls.name != "VideoRLDataset"
    ):
        raise ValueError("Mixed video RL requires VideoRLDataset's explicit image schema")


def training_config(args):
    """Compose the exact config passed to the native V1 entry point."""
    from hydra import compose, initialize_config_dir

    directory = local_path(args.run_dir)
    data_dir = local_path(args.data_dir)
    evaluation = args.command == "evaluate"
    output = local_path(args.output_dir) if evaluation else directory
    if evaluation and output == directory:
        raise ValueError("Evaluation needs its own --output-dir, separate from the training run")
    protocol = load_protocol(directory / "protocol.json")
    overrides = [
        f"hydra.searchpath=[file://{ROOT / 'verl/trainer/config'}]",
        f"video_rl.protocol={json.dumps(str(directory / 'protocol.json'))}",
        f"video_rl.output_dir={json.dumps(str(output))}",
        f"data.train_files={json.dumps(str(data_dir / 'train.jsonl'))}",
        f"data.val_files={json.dumps(str(data_dir / 'val.jsonl'))}",
        f"actor_rollout_ref.rollout.multi_turn.tool_config_path={json.dumps(str(directory / 'tools.json'))}",
        f"actor_rollout_ref.rollout.agent.agent_loop_config_path={json.dumps(str(CONFIG_DIR / 'h3_agent.yaml'))}",
        f"trainer.default_local_dir={json.dumps(str(output / 'checkpoints'))}",
        f"trainer.rollout_data_dir={json.dumps(str(output / 'rollouts'))}",
        f"trainer.validation_data_dir={json.dumps(str(output / 'validation'))}",
        *sample_overrides(protocol),
        *(
            [
                f"actor_rollout_ref.model.path={json.dumps(args.model)}",
                "trainer.val_before_train=true",
                "trainer.val_only=true",
                "trainer.resume_mode=disable",
            ]
            if evaluation
            else []
        ),
        *(LOOKAHEAD_OVERRIDES if getattr(args, "async_lookahead", False) else ()),
        *args.overrides,
    ]
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        config = compose(config_name="rl", overrides=overrides)
    if evaluation and (
        not config.trainer.val_before_train
        or not config.trainer.val_only
        or config.trainer.resume_mode != "disable"
        or config.trainer.resume_from_path is not None
        or config.actor_rollout_ref.model.path != args.model
    ):
        raise ValueError("Evaluation loads --model and requires val_only, val_before_train, and resume_mode=disable")
    check_sample_settings(protocol, config)
    runtime_protocol(protocol, config.video_rl)
    if not evaluation and config.video_rl.get("no_call", "forfeit") == "drop" and not config.video_rl.async_lookahead:
        raise ValueError("video_rl.no_call=drop needs --async-lookahead: the video cohort trainer masks those turns")
    # vLLM stops at max_model_len minus the prompt without reporting a shorter cap.
    context = config.actor_rollout_ref.rollout.max_model_len
    longest = max(
        config.actor_rollout_ref.rollout.response_length, config.video_rl.get("eval_max_response_length") or 0
    )
    if context is not None and context < config.data.max_prompt_length + longest:
        raise ValueError(
            f"rollout.max_model_len ({context}) must fit data.max_prompt_length plus the longest training or "
            f"evaluation response ({config.data.max_prompt_length} + {longest})"
        )
    if config.video_rl.async_lookahead:
        from .cohort_config import validate_config

        if evaluation:
            raise ValueError("Use synchronous evaluation; lookahead applies to training")
        validate_config(config)
    elif config.trainer.v1.trainer_mode != "sync" or config.trainer.v1.trainer_class is not None:
        raise ValueError("Use --async-lookahead for the video cohort trainer, or keep synchronous V1")
    group_size = protocol["group_size"]
    if (
        not config.trainer.use_v1
        or config.algorithm.adv_estimator != "grpo"
        or config.actor_rollout_ref.rollout.n != group_size
        or config.actor_rollout_ref.rollout.val_kwargs.n != 1
    ):
        raise ValueError(f"Keep V1 GRPO, {group_size} training rollouts, and one validation rollout")
    multi_turn = config.actor_rollout_ref.rollout.multi_turn
    if multi_turn.max_assistant_turns is not None or multi_turn.max_user_turns is not None:
        raise ValueError("The terminal H3 loop enforces its own turn limit after executing the tool")
    if config.data.apply_chat_template_kwargs:
        raise ValueError("Set chat-template options in dataset rows, not in the trainer config")
    if config.data.filter_overlong_prompts:
        raise ValueError("Use the launcher's token check, which includes each row's tools and chat-template options")
    if config.distillation.enabled:
        raise ValueError("This preset uses video rewards without policy distillation")
    if (
        config.actor_rollout_ref.rollout.agent.agent_loop_manager_class
        != "examples.video_agents.agent.TournamentManager"
        or not multi_turn.enable
        or multi_turn.format != "qwen3_coder"
        or multi_turn.max_parallel_calls != 1
        or config.reward.reward_model.enable
    ):
        raise ValueError("Keep the terminal H3 agent, native Qwen tool parser, and tournament reward manager")
    for actual, expected in (
        (config.video_rl.protocol, directory / "protocol.json"),
        (config.video_rl.output_dir, output),
        (config.trainer.default_local_dir, output / "checkpoints"),
        (config.trainer.rollout_data_dir, output / "rollouts"),
        (config.trainer.validation_data_dir, output / "validation"),
        (multi_turn.tool_config_path, directory / "tools.json"),
        (config.actor_rollout_ref.rollout.agent.agent_loop_config_path, CONFIG_DIR / "h3_agent.yaml"),
    ):
        if local_path(actual) != expected:
            raise ValueError("Use the prepared experiment's protocol and tool/agent configuration")
    return config, overrides


def check_tokens(config):
    """Count the same tools and image tokens seen by the native rollout processor.

    VIDEO_RL_TOKEN_CHECK_WORKERS > 1 counts rows in that many worker processes (same result, faster).
    """
    from omegaconf import OmegaConf

    from verl.utils import hf_processor, hf_tokenizer

    tokenizer = hf_tokenizer(
        config.actor_rollout_ref.model.path, trust_remote_code=config.actor_rollout_ref.model.trust_remote_code
    )
    datasets = {split: read_jsonl(local_path(config.data[f"{split}_files"])) for split in ("train", "val")}
    multimodal = any(row.get("images") for rows in datasets.values() for row in rows)
    processor = None
    if multimodal:
        processor = hf_processor(
            config.actor_rollout_ref.model.path, trust_remote_code=config.actor_rollout_ref.model.trust_remote_code
        )
        if processor is None or getattr(processor, "image_processor", None) is None:
            raise ValueError("Mixed I2V RL requires a vision-capable policy checkpoint and image processor")
    lengths = {}
    workers = int(os.environ.get("VIDEO_RL_TOKEN_CHECK_WORKERS", "1"))
    for split in ("train", "val"):
        path = local_path(config.data[f"{split}_files"])
        rows = datasets[split]
        size, preview = prompt_tokens(rows[0], tokenizer, processor, config.data)
        sizes = [size]
        if workers > 1 and len(rows) > 1:
            # Ref2VA observations (several images, frame lists) take seconds each to process; count them in
            # parallel worker processes with the same tokenizer, processor and data settings.
            import multiprocessing

            context = multiprocessing.get_context("spawn")
            settings = (
                config.actor_rollout_ref.model.path,
                config.actor_rollout_ref.model.trust_remote_code,
                multimodal,
                OmegaConf.to_container(config.data, resolve=True),
            )
            with context.Pool(workers, initializer=_token_worker_init, initargs=settings) as pool:
                sizes += pool.map(_token_worker_count, rows[1:], chunksize=8)
        else:
            sizes += [prompt_tokens(row, tokenizer, processor, config.data)[0] for row in rows[1:]]
        if max(sizes) > config.data.max_prompt_length:
            raise ValueError(f"{split} tool prompt exceeds data.max_prompt_length: {max(sizes)}")
        lengths[split] = max(sizes)
        write_json(path.with_suffix(".preview.json"), rows[0])
        atomic_text(
            path.with_suffix(".preview.txt"),
            preview,
        )
    return lengths


_TOKEN_WORKER = {}


def _token_worker_init(model_path, trust_remote_code, multimodal, data_config):
    from omegaconf import OmegaConf

    from verl.utils import hf_processor, hf_tokenizer

    _TOKEN_WORKER["tokenizer"] = hf_tokenizer(model_path, trust_remote_code=trust_remote_code)
    _TOKEN_WORKER["processor"] = hf_processor(model_path, trust_remote_code=trust_remote_code) if multimodal else None
    _TOKEN_WORKER["data"] = OmegaConf.create(data_config)


def _token_worker_count(row):
    return prompt_tokens(row, _TOKEN_WORKER["tokenizer"], _TOKEN_WORKER["processor"], _TOKEN_WORKER["data"])[0]


def prompt_tokens(row, tokenizer, processor, data_config):
    """Use verl's own placeholder expansion and vision extraction for length checks."""
    options = {**row["chat_template_kwargs"], "tools": row["tools"], "add_generation_prompt": True}
    if processor is None:
        return (
            len(tokenizer.apply_chat_template(row["prompt"], **options, tokenize=True, return_dict=False)),
            tokenizer.apply_chat_template(row["prompt"], **options, tokenize=False),
        )
    from types import SimpleNamespace

    from verl.utils.dataset.rl_dataset import RLHFDataset
    from verl.utils.tokenizer import build_multimodal_processor_inputs

    from .image_assets import upright_observation

    context = SimpleNamespace(processor=processor, image_key="images", video_key="videos", audio_key="audios")
    messages = RLHFDataset._build_messages(context, deepcopy(row), key="prompt")
    messages = upright_observation(messages)
    rendered = processor.apply_chat_template(messages, **options, tokenize=False)
    # AgentLoop derives this from the processor, independently of dataset filtering overrides.
    patch_size = getattr(processor.image_processor, "patch_size", 14)
    images, videos, audios = RLHFDataset._process_multi_modal_info(messages, patch_size, data_config)
    if images is None and videos is None and audios is None:
        ids = tokenizer(rendered, add_special_tokens=False, return_attention_mask=False)["input_ids"]
    else:
        ids = build_multimodal_processor_inputs(
            processor,
            text=[rendered],
            images=images,
            videos=videos,
            audio=audios,
            mm_processor_kwargs=data_config.get("mm_processor_kwargs", {}),
        )["input_ids"][0]
    return len(ids), rendered


def train(args) -> dict:
    """Launch native training or validation; preview cost/configuration by default."""
    from omegaconf import OmegaConf

    directory = local_path(args.run_dir)
    evaluation = args.command == "evaluate"
    output = local_path(args.output_dir) if evaluation else directory
    protocol = load_protocol(directory / "protocol.json")
    config, overrides = training_config(args)
    if read_json(directory / "tools.json") != tool_config(directory, local_path(config.data.train_files)):
        raise ValueError("Prepared H3 tool configuration changed")
    for split in ("train", "val"):
        path = local_path(config.data[f"{split}_files"])
        if {"path": str(path), "sha256": file_sha256(path)} != protocol["datasets"][split]:
            raise ValueError(f"{split} data differs from the frozen experiment")
    batch = config.data.train_batch_size
    if batch < 1 or batch > len(protocol["samples"]["train"]):
        raise ValueError("Training batch must fit in the prepared dataset")
    command = [
        sys.executable,
        "-m",
        "verl.trainer.main_ppo",
        f"--config-path={CONFIG_DIR}",
        "--config-name=rl",
        *overrides,
    ]
    summary = {
        "mode": "evaluate" if evaluation else "train",
        "output_dir": str(output),
        "model": config.actor_rollout_ref.model.path,
        "h3_model": protocol["h3"]["model"],
        "h3_endpoints": protocol["h3_endpoints"],
        "h3_phase_timeouts": phase_budgets(config.video_rl),
        "h3_worker_timeout_seconds": worker_timeout(config.video_rl, config.video_rl.timeouts.h3),
        "reference_h3": protocol["reference_h3"],
        "train_prompts": len(protocol["samples"]["train"]),
        "eval_prompts": len(protocol["samples"]["val"]),
        "videos_per_training_batch": 0 if evaluation else protocol["group_size"] * batch,
        "judgments_per_training_batch": 0
        if evaluation
        else protocol["group_size"] * (protocol["group_size"] - 1) * batch,
        "videos_per_evaluation": len(protocol["samples"]["val"]),
        "judgments_per_evaluation": 2
        * sum(len(sample_reference_fields(protocol, sample)) for sample in protocol["samples"]["val"]),
        "training_judge": protocol["judge"]["judge_model"],
        "evaluation_judge": evaluation_judge(protocol, config.video_rl)["judge_model"],
        "max_response_tokens": {
            "training": config.actor_rollout_ref.rollout.response_length,
            "evaluation": config.video_rl.get("eval_max_response_length")
            or config.actor_rollout_ref.rollout.response_length,
        },
        "llm_timeout_seconds": {
            "training": config.video_rl.timeouts.llm,
            "evaluation": config.video_rl.get("eval_llm_timeout") or config.video_rl.timeouts.llm,
        },
        "reference_fields": list(reference_fields(protocol)),
        "reference_fields_by_task": protocol.get("reference_fields_by_task"),
        "execute": args.execute,
        "command": shlex.join(command),
    }
    if args.check_tokens or args.execute:
        summary["max_prompt_tokens"] = check_tokens(config)
    print(json.dumps(summary, indent=2), flush=True)
    if args.execute:
        if protocol.get("h3_api_version") == 2:
            readiness = h3.server_status(protocol)
            if not readiness["all_ready"]:
                raise RuntimeError(f"Mixed RL needs a ready v2 H3 gateway; run the status command: {readiness}")
        with run_lock(output):
            name = "evaluation-config.json" if evaluation else "training-config.json"
            freeze_json(output / name, OmegaConf.to_container(config, resolve=True))
            env = {**os.environ, "TENSORBOARD_DIR": str(output / "tensorboard")}
            subprocess.run(command, cwd=ROOT, env=env, check=True)
    return summary


def parse_args(argv=None):
    """Keep preparation offline and make paid training an explicit command flag."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    from .mixed_data import add_parser
    from .ref2va_data import add_parser as add_joint_parser
    from .routing_data import add_parser as add_routing_parser

    add_parser(commands)
    add_joint_parser(commands)
    add_routing_parser(commands)
    prep = commands.add_parser("prepare")
    prep.add_argument("--run-dir", type=Path, required=True)
    prep.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    prep.add_argument("--train-file", type=Path, default=ROOT / "data/prompt_rewrite_rl.jsonl")
    prep.add_argument("--eval-dataset", type=Path, default=DEFAULT_DATASET)
    prep.add_argument("--references", type=Path, default=DEFAULT_REFERENCES)
    prep.add_argument("--eval-repo", type=Path, default=DEFAULT_EVAL_REPO)
    h3.add_arguments(prep)
    prep.add_argument("--poll-interval", type=float, default=1)
    prep.add_argument("--group-size", type=int, default=GROUP_SIZE)
    prep.add_argument("--groups-per-worker", type=int, default=5)
    prep.add_argument("--h3-concurrency-per-worker", type=int, default=5)
    status = commands.add_parser("status", help="Read H3 readiness and any reported model provenance; no generation")
    status.add_argument("--run-dir", type=Path, required=True)
    status.add_argument("--timeout", type=float, default=5)
    timings = commands.add_parser("timings", help="Summarize stage latency, failures, and interrupted work offline")
    timings.add_argument("--run-dir", type=Path, required=True)
    for mode in ("train", "evaluate"):
        launch = commands.add_parser(mode)
        launch.add_argument("--run-dir", type=Path, required=True)
        launch.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
        if mode == "evaluate":
            launch.add_argument("--output-dir", type=Path, required=True)
            launch.add_argument("--model", required=True, help="Base model or exported Hugging Face checkpoint")
        launch.add_argument("--execute", action="store_true")
        launch.add_argument("--check-tokens", action="store_true")
        if mode == "train":
            launch.add_argument("--async-lookahead", action="store_true", help="Prefetch one complete policy batch")
        launch.add_argument("overrides", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if getattr(args, "overrides", None) and args.overrides[0] == "--":
        args.overrides = args.overrides[1:]
    return args


def main(argv=None):
    """Prepare, train, evaluate, or inspect the configured H3 service."""
    args = parse_args(argv)
    if args.command == "prepare":
        print(json.dumps(prepare(args), indent=2))
    elif args.command == "prepare-mixed":
        from .mixed_data import prepare as prepare_mixed

        print(json.dumps(prepare_mixed(args), indent=2))
    elif args.command == "prepare-joint":
        from .ref2va_data import prepare as prepare_joint

        print(json.dumps(prepare_joint(args), indent=2))
    elif args.command == "prepare-routing":
        from .routing_data import prepare as prepare_routing

        print(json.dumps(prepare_routing(args), indent=2))
    elif args.command == "status":
        protocol = load_protocol(local_path(args.run_dir) / "protocol.json")
        result = h3.server_status(protocol, timeout=args.timeout)
        print(json.dumps(result, indent=2))
        return 0 if result["all_ready"] else 1
    elif args.command == "timings":
        print(json.dumps(summarize_timings(local_path(args.run_dir)), indent=2))
    else:
        train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
