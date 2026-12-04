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
"""Video tournaments using the existing H3 worker, Gemini runner, and pair scorer."""

import itertools
import subprocess
from math import isfinite
from pathlib import Path

from . import h3, judge, ref2va_judging, scoring
from .config import CANDIDATE, judging_protocol, reference_fields, sample_reference_fields
from .dataset import verify_references
from .h3_request import request_summary
from .image_assets import image_bytes, reference_image_fields
from .observability import ProviderError, record_event, timed_stage
from .storage import file_sha256, fingerprint, freeze_json, read_json, run_lock, write_json

GROUP_SIZE = 4
INVALID_REWARD = -1.0
# Training rewards for turns without a video (video_rl.no_call, video_rl.invalid_call). "forfeit" scores the
# turn INVALID_REWARD and gives each sibling a win. A turn without a tool call can instead be dropped: it is
# not a player, and the cohort trainer keeps it out of the GRPO statistics and the loss. A rule-breaking
# call can instead "lose": it plays and loses every game, scoring 0 as in held-out evaluation.
NO_CALL_POLICIES = ("forfeit", "drop")
INVALID_CALL_POLICIES = ("forfeit", "lose")
NO_CALL_REASON = "no tool call"
TIMEOUT_STAGES = ("llm", "h3", "h3_request", "judge_request", "judge_file", "judge_control", "judge_pass")


def check_dependencies(protocol: dict):
    """Refuse to mix evaluator versions inside a training run."""
    for relative, digest in protocol["dependencies"].items():
        if file_sha256(Path(protocol["eval_repo"]) / relative) != digest:
            raise ValueError(f"Evaluator changed since preparation: {relative}")


def load_protocol(path: Path) -> dict:
    """Load a frozen experiment without importing models or reading credentials."""
    protocol = read_json(path)
    if read_json(path.with_name("protocol-sha256.json")) != fingerprint(protocol):
        raise ValueError("RL protocol changed; prepare a new run directory")
    if protocol.get("task") != "h3_tournament":
        raise ValueError("Expected an H3 tournament protocol")
    validate_group_size(protocol.get("group_size"))
    if protocol.get("h3_backend") != h3.BACKEND:
        raise ValueError("Expected a self-hosted Sol-H3 protocol; the H3 Max API is disabled")
    fields = reference_fields(protocol)
    if not fields or len(set(fields)) != len(fields):
        raise ValueError("Expected a nonempty, unique evaluation reference list")
    by_task = protocol.get("reference_fields_by_task")
    if by_task is not None and any(not v or not set(v) <= set(fields) for v in by_task.values()):
        raise ValueError("Each task's evaluation references must be a nonempty subset of the frozen list")
    for sample in protocol["samples"]["val"]:
        expected = sample_reference_fields(protocol, sample)
        if set(sample.get("references", {})) != set(expected):
            raise ValueError(f"Evaluation references changed; prepare a new run directory with: {', '.join(expected)}")
    check_dependencies(protocol)
    return protocol


def validate_group_size(value) -> int:
    """Require at least two siblings so every valid candidate has an opponent."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 2:
        raise ValueError("Tournament group_size must be an integer of at least 2")
    return value


def evaluation_judge(protocol: dict, settings) -> dict:
    """Held-out judge: the frozen eval_judge with this launch's eval_judge_model and eval_judge_video_resolution.

    Only those fields change (same instructions, thinking and video processing), and only direct Vertex judges are
    accepted. The frozen protocol and its hash stay as prepared, so cached policy turns still resume.
    """
    from .gemini_transport import VERTEX_MODELS, check_video_resolution

    # Without a frozen eval_judge, evaluation uses the training judge, including its launch-time video resolution.
    judge = dict(protocol["eval_judge"]) if "eval_judge" in protocol else training_judge(protocol, settings)
    model = settings.get("eval_judge_model")
    if model is not None:
        if model not in VERTEX_MODELS:
            raise ValueError(
                f"video_rl.eval_judge_model must be a direct Vertex judge: {', '.join(sorted(VERTEX_MODELS))}"
            )
        judge["judge_model"] = model
    resolution = settings.get("eval_judge_video_resolution")
    if resolution is not None:
        judge["video_resolution"] = check_video_resolution(
            judge["judge_model"], resolution, "video_rl.eval_judge_video_resolution"
        )
    return judge


def training_judge(protocol: dict, settings) -> dict:
    """Training judge: the frozen judge, with this launch's video_rl.judge_video_resolution (Vertex only)."""
    from .gemini_transport import check_video_resolution

    judge = dict(protocol["judge"])
    resolution = settings.get("judge_video_resolution")
    if resolution is not None:
        judge["video_resolution"] = check_video_resolution(
            judge["judge_model"], resolution, "video_rl.judge_video_resolution"
        )
    return judge


def runtime_protocol(protocol: dict, settings) -> dict:
    """Attach the launch-time provider limits from video_rl; the frozen identity is kept."""
    from .h3_deadlines import phase_budgets

    timeouts = dict(settings.get("timeouts") or {})
    if set(timeouts) != set(TIMEOUT_STAGES):
        raise ValueError(f"video_rl.timeouts must set exactly: {', '.join(TIMEOUT_STAGES)}")
    seconds = timeouts.values()
    if any(isinstance(v, bool) or not isinstance(v, int | float) or not isfinite(v) or v <= 0 for v in seconds):
        raise ValueError("video_rl.timeouts must be positive, finite seconds")
    attempts = settings.get("judge_max_attempts")
    if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 1:
        raise ValueError("video_rl.judge_max_attempts must be a positive integer")
    concurrency = settings.get("judge_concurrency", 1)
    if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1:
        raise ValueError("video_rl.judge_concurrency must be a positive integer")
    policy = settings.get("judge_failure_policy", "drop")
    if policy not in {"drop", "neutral"}:
        raise ValueError("video_rl.judge_failure_policy must be drop or neutral")
    streaming = settings.get("judge_streaming", False)
    if not isinstance(streaming, bool):
        raise ValueError("video_rl.judge_streaming must be boolean")
    eval_groups = settings.get("eval_groups_per_worker")
    if eval_groups is not None and (type(eval_groups) is not int or eval_groups < 1):
        raise ValueError("video_rl.eval_groups_per_worker must be a positive integer or null")
    eval_cap = settings.get("eval_max_response_length")
    if eval_cap is not None and (type(eval_cap) is not int or eval_cap < 1):
        raise ValueError("video_rl.eval_max_response_length must be a positive integer or null")
    eval_llm = settings.get("eval_llm_timeout")
    if eval_llm is not None and (
        isinstance(eval_llm, bool) or not isinstance(eval_llm, int | float) or not isfinite(eval_llm) or eval_llm <= 0
    ):
        raise ValueError("video_rl.eval_llm_timeout must be positive, finite seconds or null")
    fraction = settings.get("max_judge_fallback_fraction", 0.75)
    if (
        isinstance(fraction, bool)
        or not isinstance(fraction, int | float)
        or not isfinite(fraction)
        or not 0 <= fraction <= 1
    ):
        raise ValueError("video_rl.max_judge_fallback_fraction must be between 0 and 1")
    repair = dict(settings.get("eval_repair") or {"enabled": False})
    if type(repair.get("enabled")) is not bool:
        raise ValueError("video_rl.eval_repair.enabled must be boolean")
    if repair["enabled"]:
        for name in ("request_timeout", "pass_timeout"):
            value = repair.get(name)
            if isinstance(value, bool) or not isinstance(value, int | float) or not isfinite(value) or value <= 0:
                raise ValueError(f"video_rl.eval_repair.{name} must be finite and positive")
        if repair["pass_timeout"] <= attempts * repair["request_timeout"] + timeouts["judge_file"]:
            raise ValueError("Evaluation pass timeout must cover all interaction attempts, uploads and backoff")
    output = settings.get("output_dir")
    background_cleanup = settings.get("judge_background_cleanup", False)
    if type(background_cleanup) is not bool:
        raise ValueError("video_rl.judge_background_cleanup must be boolean")
    limits = dict(settings.get("judge_limits") or {})
    if limits and (
        set(limits) != {"comparisons", "uploads", "deletions", "cleanup_backlog"}
        or any(type(value) is not int or value < 1 for value in limits.values())
    ):
        raise ValueError("video_rl.judge_limits requires positive comparisons, uploads, deletions, cleanup_backlog")
    if background_cleanup and (not output or output == "???"):
        raise ValueError("Background cleanup requires video_rl.output_dir")
    no_call = settings.get("no_call", "forfeit")
    if no_call not in NO_CALL_POLICIES:
        raise ValueError(f"video_rl.no_call must be one of: {', '.join(NO_CALL_POLICIES)}")
    invalid_call = settings.get("invalid_call", "forfeit")
    if invalid_call not in INVALID_CALL_POLICIES:
        raise ValueError(f"video_rl.invalid_call must be one of: {', '.join(INVALID_CALL_POLICIES)}")
    eval_judge = evaluation_judge(protocol, settings)
    eval_override = any(settings.get(key) is not None for key in ("eval_judge_model", "eval_judge_video_resolution"))
    reward_judge = training_judge(protocol, settings)
    secondary = settings.get("judge_secondary")
    if secondary is not None:
        secondary = dict(secondary)
        counts = ("primary_attempts", "attempts", "concurrency")
        if not {"model", *counts} <= set(secondary) <= {"model", *counts, "video_resolution"}:
            raise ValueError(
                "video_rl.judge_secondary requires model, primary_attempts, attempts and concurrency "
                "(and accepts video_resolution)"
            )
        if secondary["model"] not in judge.SECONDARY_JUDGE_MODELS:
            raise ValueError(f"Unsupported secondary judge: {secondary['model']}")
        if secondary["model"] == protocol["judge"]["judge_model"]:
            raise ValueError("The secondary judge must differ from the primary judge")
        if any(type(secondary[name]) is not int or secondary[name] < 1 for name in counts):
            raise ValueError("video_rl.judge_secondary attempts and concurrency must be positive integers")
        # Its own media resolution for video parts on the Gemini API; null keeps the protocol as before.
        from .gemini_transport import check_video_resolution

        resolution = secondary.pop("video_resolution", None)
        if resolution is not None:
            secondary["video_resolution"] = check_video_resolution(
                secondary["model"], resolution, "video_rl.judge_secondary.video_resolution", gemini_api=True
            )
        # Training only: it replaces neutral imputation in the streamed tournament.
        if policy != "neutral" or not streaming:
            raise ValueError("video_rl.judge_secondary requires judge_failure_policy=neutral and judge_streaming")
    return {
        **protocol,
        **h3.recovery_settings(settings),
        "timeouts": timeouts,
        "h3_phase_timeouts": phase_budgets(settings),
        "judge_max_attempts": attempts,
        "judge_concurrency": concurrency,
        "judge_failure_policy": policy,
        "judge_streaming": streaming,
        "eval_groups_per_worker": eval_groups,
        "eval_max_response_length": eval_cap,
        "eval_llm_timeout": eval_llm,
        "eval_repair": repair,
        "judge_background_cleanup": background_cleanup,
        "judge_limits": limits,
        **({"provider_recovery_root": str(Path(output) / "provider-recovery")} if output and output != "???" else {}),
        "max_judge_fallback_fraction": fraction,
        "no_call": no_call,
        "invalid_call": invalid_call,
        **({"judge_secondary": secondary} if secondary is not None else {}),
        # Applying the launch settings twice gives the same protocol: the second pass reads these resolved judges.
        "judge": reward_judge,
        **({"eval_judge": eval_judge} if "eval_judge" in protocol or eval_override else {}),
        "protocol_sha256": protocol.get("protocol_sha256", fingerprint(protocol)),
    }


def generate_video(directory: Path, protocol: dict, request: dict) -> dict:
    """Execute the policy's complete Sol-H3 request using the existing durable worker."""
    from .h3_deadlines import phase_budgets, worker_timeout

    task = {
        "id": "candidate",
        "request": request,
        "state": str(directory / "state.json"),
        "output": str(directory / "video.mp4"),
    }
    worker_protocol = {
        **{key: protocol[key] for key in ("h3", "h3_endpoints", "media_profile", "eval_repo")},
        **({"h3_token_file": protocol["h3_token_file"]} if "h3_token_file" in protocol else {}),
        "timeouts": {"h3_request": protocol["timeouts"]["h3_request"]},
        "rl_protocol_sha256": protocol["protocol_sha256"],
        **({"h3_api_version": protocol["h3_api_version"]} if "h3_api_version" in protocol else {}),
    }
    budgets = phase_budgets(protocol)
    if budgets:
        worker_protocol["h3_phase_timeouts"] = budgets
    log_path = directory / "h3-worker.log"
    with run_lock(directory):
        freeze_json(directory / "protocol.json", worker_protocol)
        freeze_json(directory / "generation.json", [task])
        timeout = worker_timeout(protocol, protocol["timeouts"]["h3"])
        # Recovery settings are launch-time flags, not new frozen inputs. The
        # outer deadline includes every retry and regeneration in the subprocess.
        try:
            with (
                timed_stage(directory / "timings.jsonl", "h3_worker", timeout_seconds=timeout),
                log_path.open("ab") as log,
            ):
                subprocess.run(
                    h3.worker_command(
                        directory,
                        protocol["poll_interval"],
                        timeout,
                        max_request_attempts=protocol.get("h3_max_request_attempts", 3),
                        max_generation_attempts=protocol.get("h3_max_generation_attempts", 2),
                        transport_repair_seconds=protocol.get("h3_transport_repair_seconds", 0),
                    ),
                    check=True,
                    timeout=timeout,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
        except subprocess.TimeoutExpired as exc:
            raise ProviderError("h3", f"H3 exceeded {timeout}s; see {log_path} and the saved job state") from exc
        except subprocess.CalledProcessError as exc:
            state = read_json(Path(task["state"])) if Path(task["state"]).exists() else {}
            detail = f"{state.get('status')}: {state.get('error')}; see {log_path}"
            if state.get("error_stage") in {"artifact", "configuration", "protocol"}:
                raise RuntimeError(f"H3 worker failed ({detail})") from exc
            if state.get("status") in h3.TERMINAL_FAILURES or (
                state.get("status") == "error" and state.get("error_stage") == "provider"
            ):
                raise ProviderError("h3", f"H3 service failed ({detail})") from exc
            # Artifact, configuration, and worker-code errors must remain fatal.
            raise RuntimeError(f"H3 worker failed ({detail})") from exc
        state, path = read_json(Path(task["state"])), Path(task["output"])
        if (
            state.get("status") != "succeeded"
            or any(state.get(key) != value for key, value in h3.identity(task, protocol).items())
            or state.get("sha256") != file_sha256(path)
            or state.get("bytes") != path.stat().st_size
        ):
            raise RuntimeError(f"Incomplete or mismatched H3 result: {directory}")
        h3.validate_media(state.get("media", {}), request, protocol["media_profile"])
        return {
            "status": "succeeded",
            "prompt": request["prompt"],
            # Keep image payloads in the durable generation artifact, not in every
            # trajectory, reward input, streaming context, and transfer-queue row.
            "request": request_summary(request) if protocol.get("tool_contract") == "urn:verl:sol-h3:3" else request,
            "path": str(path),
            "sha256": state["sha256"],
            "task_id": state["task_id"],
            "state": task["state"],
        }


def tournament_manifests(sample: dict, candidates: list[dict], protocol: dict) -> dict:
    """Build every unordered matchup and its reverse orientation."""
    group_size = validate_group_size(protocol["group_size"])
    if len(candidates) != group_size:
        raise ValueError(f"Training requires exactly {group_size} candidate trajectories")
    pairs = {}
    for i, j in itertools.combinations(range(group_size), 2):
        if candidates[i]["status"] != "succeeded" or candidates[j]["status"] != "succeeded":
            continue
        pairs[f"{i}_vs_{j}"] = {
            "prompt_id": sample["id"],
            "prompt": sample["prompt"],
            "source": sample["source"],
            "reference": f"candidate_{j}",
            "model_A": f"candidate_{i}",
            "model_B": f"candidate_{j}",
            "video_path_A": candidates[i]["path"],
            "video_path_B": candidates[j]["path"],
            **reference_image_fields(sample),
        }
        if ref2va_judging.is_ref2va(sample):
            pairs[f"{i}_vs_{j}"].update(ref2va_judging.pair_fields(sample))
        elif "request" in sample or sample.get("target"):
            from .mixed_data import original_request

            pairs[f"{i}_vs_{j}"]["prompt"] = original_request(sample)
    base = {
        "schema_version": 1,
        **judge.task_instructions(protocol, [sample]),
        "metadata": {"pair_count": len(pairs), "prompt_count": 1, "excluded_models": []},
    }
    return {
        "original": {**base, "pairs": pairs},
        "swapped": {**base, "pairs": {key: judge.swap_pair(pair) for key, pair in pairs.items()}},
    }


def run_judgments(directory: Path, protocol: dict, manifests: dict, *, allow_fallback: bool = False) -> dict:
    """Reuse real votes; training can persist explicit neutral votes after provider failures."""
    judge.freeze_manifests(directory, manifests)
    results = {}
    for order in judge.ORDERS:
        manifest = manifests[order]
        path = directory / "judge" / f"judgments-{order}.jsonl"
        manifest_path = directory / "judge" / f"manifest-{order}.json"
        log_path = directory / "judge" / f"runner-{order}.log"
        completed, _ = judge.read_judgments(path, manifest, manifest_path, protocol["judge"])
        fallback_path = directory / "judge" / f"fallbacks-{order}.json"
        fallbacks = (
            judge.read_fallbacks(fallback_path, manifest, manifest_path, protocol["judge"]) if allow_fallback else {}
        )
        if set(completed) & set(fallbacks):
            raise ValueError(f"Conflicting real and fallback judgments: {fallback_path}")
        completed.update(fallbacks)
        pending = set(manifest["pairs"]) - set(completed)
        timed_out = False
        if pending:
            timeout = protocol["timeouts"]["judge_pass"]
            ref2va = any(ref2va_judging.is_ref2va_pair(pair) for pair in manifest["pairs"].values())
            media_cache = ref2va_judging.media_cache_dir(protocol, directory) if ref2va else None
            try:
                with (
                    timed_stage(directory / "judge/timings.jsonl", "gemini_pass", order=order, timeout_seconds=timeout),
                    log_path.open("ab") as log,
                ):
                    subprocess.run(
                        judge.command(
                            directory, protocol, order, pending, allow_fallback=allow_fallback, media_cache=media_cache
                        ),
                        check=True,
                        timeout=timeout,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
            except subprocess.TimeoutExpired as exc:
                timed_out = True
                # The runner writes judgments before deleting its remote files.
                # subprocess.run has killed and reaped the timed-out process;
                # complete, identity-validated results remain usable even if
                # cleanup did not finish. Only training may neutralize missing
                # judgments; invalid identities always fail.
                completed, _ = judge.read_judgments(path, manifest, manifest_path, protocol["judge"])
                if set(completed) | set(fallbacks) != set(manifest["pairs"]) and not allow_fallback:
                    detail = judgment_failure(path, set(manifest["pairs"]) - set(completed), log_path)
                    raise ProviderError("gemini", f"Gemini {order} pass exceeded {timeout}s; {detail}") from exc
                if set(completed) == set(manifest["pairs"]):
                    record_event(
                        directory / "judge/timings.jsonl",
                        "gemini_pass",
                        "timeout_with_complete_ledger",
                        order=order,
                        completed_pairs=len(completed),
                        cleanup_status="unconfirmed",
                    )
            except subprocess.CalledProcessError as exc:
                if not judge.judgment_errors(path, pending):
                    raise RuntimeError(f"Gemini runner crashed without recording an error; see {log_path}") from exc
                if not allow_fallback:
                    detail = judgment_failure(path, pending, log_path)
                    raise ProviderError("gemini", f"Gemini {order} comparisons failed; {detail}") from exc
            completed, _ = judge.read_judgments(path, manifest, manifest_path, protocol["judge"])
            if allow_fallback:
                errors = judge.read_failure_rows(path, manifest, manifest_path, protocol["judge"])
                # Classify every unfinished recorded error, including auth errors
                # written before the subprocess reached its outer deadline.
                reasons = {key: judge.fallback_reason(row) for key, row in errors.items() if key not in completed}
                for key in sorted(set(manifest["pairs"]) - set(completed) - set(fallbacks)):
                    reason = reasons.get(key, "pass_timeout" if timed_out else None)
                    if reason is None:
                        raise RuntimeError(
                            f"Gemini runner left {key} without a result or recorded failure; see {log_path}"
                        )
                    fallbacks[key] = judge.neutral_fallback(
                        key, manifest, manifest_path, protocol["judge"], reason, errors.get(key)
                    )
                if fallbacks:
                    write_json(fallback_path, [fallbacks[key] for key in sorted(fallbacks)])
                    record_event(
                        directory / "judge/timings.jsonl",
                        "gemini_fallback",
                        "recorded",
                        order=order,
                        count=len(fallbacks),
                        policy="neutral-v1",
                    )
                completed.update(fallbacks)
        if missing := set(manifest["pairs"]) - set(completed):
            detail = judgment_failure(path, missing, log_path)
            raise ProviderError("gemini", f"Gemini {order} pass left comparisons unjudged; {detail}")
        results[order] = completed
    return results


def judgment_failure(path: Path, pair_ids: set, log_path: Path) -> str:
    """Name the failed comparisons, their recorded errors, and where to look."""
    errors = judge.judgment_errors(path, pair_ids)
    listed = "; ".join(f"{pair_id}: {errors.get(pair_id, 'no result')[:300]}" for pair_id in sorted(pair_ids))
    return f"{listed}; see {path} and {log_path}"


def is_no_call(candidate: dict) -> bool:
    """The turn ended without a parsable tool call, so it never reached the tool."""
    return candidate["status"] == "invalid_call" and str(candidate.get("reason", "")).startswith(NO_CALL_REASON)


def tournament_rewards(
    candidates: list[dict],
    manifests: dict,
    judgments: dict,
    *,
    no_call: str = "forfeit",
    invalid_call: str = "forfeit",
) -> list[dict]:
    """Average pair wins, with explicit forfeits for invalid policy calls.

    A valid candidate wins every game against an invalid player. With no_call="drop" a turn without a tool
    call is not a player: it gives no wins and is marked "no_call_dropped" for the trainer, which leaves it
    out of the GRPO statistics and the loss. With invalid_call="lose" a rule-breaking call scores 0 (it lost
    every game) instead of INVALID_REWARD.
    """
    if no_call not in NO_CALL_POLICIES or invalid_call not in INVALID_CALL_POLICIES:
        raise ValueError(f"Unknown invalid-turn policies: no_call={no_call!r}, invalid_call={invalid_call!r}")
    group_size = validate_group_size(len(candidates))
    valid = [c["status"] == "succeeded" for c in candidates]
    dropped = [no_call == "drop" and is_no_call(c) for c in candidates]
    players = group_size - sum(dropped)
    invalid_count = players - sum(valid)
    points = [float(invalid_count) if ok else 0.0 for ok in valid]
    pairs = manifests["original"]["pairs"]
    split_count = real_pairs = fallback_count = 0
    for key, pair in pairs.items():
        i, j = (int(value) for value in key.split("_vs_"))
        result = scoring.score_pair(
            pair, judgments["original"][key], judgments["swapped"][key], candidate=f"candidate_{i}", allow_fallback=True
        )
        points[i] += result["score"]
        points[j] += 1 - result["score"]
        fallback_count += result["fallback_count"]
        if not result["fallback_count"]:
            real_pairs += 1
            split_count += result["outcome"] == "split"
    invalid_reward = INVALID_REWARD if invalid_call == "forfeit" else 0.0

    def reward_for(point, ok, drop):
        if drop:
            return 0.0  # Never trained: the cohort trainer masks dropped turns.
        if not ok:
            return invalid_reward
        return point / (players - 1) if players > 1 else 0.5  # A lone player has no games.

    rewards = [reward_for(*values) for values in zip(points, valid, dropped, strict=True)]
    kept = [reward for reward, drop in zip(rewards, dropped, strict=True) if not drop]
    return [
        {
            "score": reward,
            "valid_call": float(ok),
            **({"no_call_dropped": float(drop)} if no_call == "drop" else {}),
            "zero_variance_group": float(len(set(kept)) <= 1),
            "order_disagreement": split_count / real_pairs if real_pairs else 0.0,
            "judge_comparisons": 2 * len(pairs),
            "judge_completed_comparisons": 2 * len(pairs) - fallback_count,
            "judge_fallback_comparisons": fallback_count,
            "judge_fallback_fraction": fallback_count / (2 * len(pairs)) if pairs else 0.0,
        }
        for reward, ok, drop in zip(rewards, valid, dropped, strict=True)
    ]


def score_group(
    directory: Path, protocol: dict, sample: dict, candidates: list[dict], *, validate: bool, streamed: bool = False
) -> list[dict]:
    """Score a training tournament or a held-out candidate against the frozen references."""
    protocol = judging_protocol(protocol, validate=validate)
    check_dependencies(protocol)
    if isinstance(sample.get("image"), dict):
        image_bytes(sample["image"])
    if any(c["status"] not in {"succeeded", "invalid_call"} for c in candidates):
        raise RuntimeError(f"Only generated videos and invalid calls can be scored; inspect {directory}")
    for candidate in candidates:
        if candidate["status"] == "succeeded" and file_sha256(Path(candidate["path"])) != candidate["sha256"]:
            raise ValueError("Candidate video changed before judging")
    with run_lock(directory):
        freeze_json(directory / "inputs.json", {"sample": sample, "candidates": candidates, "validate": validate})
        if streamed:
            from .streaming_judge import read_streamed_judgments

        def judgments_for(manifests, *, allow_fallback=False):
            if streamed:
                return read_streamed_judgments(directory, protocol, manifests, allow_fallback=allow_fallback)
            return run_judgments(directory, protocol, manifests, allow_fallback=allow_fallback)

        if validate:
            if len(candidates) != 1:
                raise ValueError("Held-out evaluation requires one candidate per prompt")
            verify_references([sample])
            valid = candidates[0]["status"] == "succeeded"
            eval_protocol = {**protocol, "name": "h3-agent", "samples": [sample]}
            manifests = judge.build_manifests(eval_protocol, {sample["id"]: candidates[0]} if valid else {})
            judgments = judgments_for(manifests)
            pairs = manifests["original"]["pairs"]
            by_reference = {pair["reference"]: key for key, pair in pairs.items()}
            result = {"valid_call": float(valid), "judge_comparisons": 2 * len(pairs)}
            fields = sample_reference_fields(protocol, sample)
            for reference in fields:
                key = by_reference.get(reference)
                result[f"vs_{reference}"] = (
                    scoring.score_pair(
                        pairs[key], judgments["original"][key], judgments["swapped"][key], candidate=CANDIDATE
                    )["score"]
                    if valid
                    else 0.0
                )
            result["score"] = sum(result[f"vs_{ref}"] for ref in fields) / len(fields)
            rewards = [result]
        else:
            manifests = tournament_manifests(sample, candidates, protocol)
            rewards = tournament_rewards(
                candidates,
                manifests,
                judgments_for(manifests, allow_fallback=protocol.get("judge_failure_policy") == "neutral"),
                no_call=protocol.get("no_call", "forfeit"),
                invalid_call=protocol.get("invalid_call", "forfeit"),
            )
        write_json(directory / "rewards.json", rewards)
        return rewards
