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
"""Prepare a joint T2V + I2V + Ref2VA run whose rows offer both Sol-H3 tools (``prepare-routing``).

The inputs are routing pool lines ``{"sample", "row"}`` (data/joint_routing_v1/build.py), already in training order:
``sample`` is the frozen protocol sample with its ``routing`` block (routing.py), ``row`` the policy's dataset row
with the tool-routing v2 system turn and both tools. This command checks every row against the prompt files of this
checkout (configs/tool_routing_v2), checks the routing blocks, splits and media, and freezes the protocol, the native
datasets and the tool registration. Judges, rubrics and evaluation references are those of ``prepare-joint``.
"""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256
from math import isfinite
from pathlib import Path

from . import h3
from .routing import OWN_TOOL, TOOLS, routing
from .storage import atomic_text, file_sha256, fingerprint, freeze_json, read_jsonl, run_lock, write_json

PROMPT_DIR = Path(__file__).with_name("configs") / "tool_routing_v2"
# The renderers behind the gateway when this command was written (2026-12-04, H200 mixed layout). Recorded for
# provenance; the gateway's /healthz does not report them.
RENDERERS = {
    "t2va_fl2va": {
        "profile": "smd-t2va-4step",
        "attention": "sol (gate off)",
        "steps": 4,
        "release": "20261204-t2va-smd4-0ac1ca7c546e",
        "workers": "8 x 2 H200",
    },
    "ref2va": {
        "profile": "smd-ref2va-4step",
        "adapter": "zjwfufu/SMD-MiniMax-H3-Ref2VA-4step@79cee597",
        "attention": "sol_bsa",
        "steps": 4,
        "release": "20261204-ref2va-res512-edf374807804 (768 default)",
        "workers": "8 x 4 H200",
    },
}
PROFILE = {
    "width": 1344,
    "height": 768,
    "fps": 24,
    "video_codec": "avc1",
    "audio_codec": "mp4a",
    "audio_sample_rate": 32000,
    "audio_channels": 2,
}


def prompt_files(directory=PROMPT_DIR):
    """The system prompt (stripped, as the rows hold it) and the two tools, sol_h3 first."""
    system = (directory / "system_prompt.txt").read_text(encoding="utf-8").strip()
    tools = json.loads((directory / "tools.json").read_text(encoding="utf-8"))
    if [tool["function"]["name"] for tool in tools] != list(TOOLS):
        raise ValueError("The routing prompt must offer sol_h3, then sol_h3_ref2va")
    return system, tools


def check_line(line, split, system, tools):
    """One pool line: its sample's routing block and its row's prompt, tools and identity."""
    sample, row = line["sample"], line["row"]
    block = routing(sample)
    if block is None:
        raise ValueError(f"Routing rows need a routing block: {sample['id']}")
    if OWN_TOOL[sample["task"]] not in block["allowed_tools"]:
        raise ValueError(f"A row's own tool must stay valid: {sample['id']}")
    if len(block["allowed_tools"]) == 2 and (sample["task"] == "t2v" or not block.get("single_image")):
        raise ValueError(f"Only one-image rows may allow both tools: {sample['id']}")
    if split == "val" and block.get("label") is not None:
        raise ValueError(f"Evaluation rows show no use label: {sample['id']}")
    info = row["extra_info"]
    if (info["id"], info["split"], info["task"]) != (sample["id"], split, sample["task"]):
        raise ValueError(f"Row identity differs from its sample: {sample['id']}")
    if row["data_source"] != f"{sample['task']}/{sample['source']}" or row["agent_name"] != "h3_terminal":
        raise ValueError(f"Unexpected row source or agent: {sample['id']}")
    prompt = row["prompt"]
    if len(prompt) != 2 or prompt[0] != {"role": "system", "content": system} or prompt[1]["role"] != "user":
        raise ValueError(f"Row system turn differs from {PROMPT_DIR}: {sample['id']}")
    if row["tools"] != tools:
        raise ValueError(f"Row tools differ from {PROMPT_DIR}: {sample['id']}")
    images = row["images"]
    if sample["task"] == "ref2va":
        if images != sample["observation"]["images"] or row["videos"] != sample["observation"]["videos"]:
            raise ValueError(f"Row media differ from the sample's observation: {sample['id']}")
    elif [image["image"] for image in images] != ([sample["image"]["path"]] if sample.get("image") else []):
        raise ValueError(f"Row image differs from the sample's: {sample['id']}")
    return sample, row


def media_files(samples):
    """Every frozen input file the run reads, by path, with its sha256 (images, reference media, eval videos)."""
    files = {}

    def add(path, digest):
        if files.setdefault(str(path), digest) != digest:
            raise ValueError(f"One file, two recorded hashes: {path}")

    for sample in samples:
        if isinstance(sample.get("image"), dict):
            add(sample["image"]["path"], sample["image"]["sha256"])
        for item in sample.get("media") or []:
            add(item["path"], item["sha256"])
        block = sample.get("routing") or {}
        if "fl2va_image" in block:
            add(block["fl2va_image"]["path"], block["fl2va_image"]["sha256"])
        for reference in (sample.get("references") or {}).values():
            add(reference["path"], reference["sha256"])
    return files


def verify_files(files, workers=16):
    def check(item):
        path, digest = item
        return None if Path(path).is_file() and file_sha256(Path(path)) == digest else path

    with ThreadPoolExecutor(max_workers=workers) as pool:
        bad = [path for path in pool.map(check, sorted(files.items())) if path]
    if bad:
        raise ValueError(f"{len(bad)} frozen input files are missing or changed, e.g. {bad[:3]}")


def policy_frames(rows):
    """Every frame file the policy's video observations list must exist."""
    missing = []
    for row in rows:
        for video in row.get("videos") or []:
            frames = video.get("video") if isinstance(video, dict) else None
            for frame in frames if isinstance(frames, list) else []:
                if not Path(frame).is_file():
                    missing.append(frame)
    if missing:
        raise ValueError(f"{len(missing)} policy video frames are missing, e.g. {missing[:3]}")


def prepare(args):
    """Freeze the routing run offline: rows, tools, rubrics, evaluation references and media hashes."""
    from .config import JUDGE_SETTINGS
    from .judge import EXTERNAL_FILES
    from .judge_worker import supports_reference_images
    from .mixed_data import OBSERVATION_MAX_PIXELS, check_splits
    from .ref2va_data import INSTRUCTIONS_VERSION, check_media_splits, rubric
    from .rl import local_path, tool_config
    from .storage import load_external
    from .tournament import validate_group_size

    system, tools = prompt_files()
    train_file = local_path(args.train_file)
    eval_files = [local_path(path) for path in args.eval_files]
    run_dir, data_dir = local_path(args.run_dir), local_path(args.data_dir)
    if not isfinite(args.poll_interval) or args.poll_interval <= 0:
        raise ValueError("Polling interval must be positive and finite")
    if min(args.groups_per_worker, args.h3_concurrency_per_worker) < 1:
        raise ValueError("Worker concurrency must be positive")
    lines = {
        "train": [check_line(line, "train", system, tools) for line in read_jsonl(train_file)],
        "val": [check_line(line, "val", system, tools) for path in eval_files for line in read_jsonl(path)],
    }
    samples = {split: [sample for sample, _ in pairs] for split, pairs in lines.items()}
    rows = {split: [deepcopy(row) for _, row in pairs] for split, pairs in lines.items()}
    for split, split_rows in rows.items():
        for index, row in enumerate(split_rows):
            row["extra_info"]["index"] = index
        ids = [sample["id"] for sample in samples[split]]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate {split} sample IDs")
    check_splits(samples["train"], samples["val"])
    check_media_splits(samples["train"], samples["val"])
    validation = samples["val"]
    reference_fields_by_task = {}
    for sample in validation:
        fields = list(sample.get("references") or {})
        if not fields or reference_fields_by_task.setdefault(sample["task"], fields) != fields:
            raise ValueError(f"Every {sample['task']} evaluation sample must have the same reference columns")
    files = media_files(samples["train"] + validation)
    verify_files(files)
    policy_frames(rows["train"] + rows["val"])
    repo = local_path(args.eval_repo)
    dependencies = {relative: file_sha256(repo / relative) for relative in EXTERNAL_FILES}
    if not supports_reference_images(load_external(repo / "scripts/run_gemini_pairwise_eval.py")):
        raise ValueError("The routing run requires an evaluator with reference_image and image upload support")
    v4 = load_external(repo / "scripts/build_pairwise_manifest.py")
    if v4.INSTRUCTIONS_VERSION != JUDGE_SETTINGS["instructions_version"]:
        raise ValueError("Expected the existing v4 Gemini rubric")
    service = h3.configuration(args.h3_endpoints, PROFILE, None, args.h3_token_file)
    if len(service["h3_endpoints"]) != 1:
        raise ValueError("The routing run uses one Sol-H3 gateway, which routes each task to its own pool")
    for key in ("duration", "seed", "width", "height"):
        service["h3"].pop(key)
    # The T2V/I2V renderer: the SMD T2VA 4-step student, not the SMD-E adapter h3.SETTINGS records.
    service["h3"].update(adapter=RENDERERS["t2va_fl2va"]["profile"], adapter_revision=None, steps=4)
    fields = [field for task in ("t2v", "i2v", "ref2va") for field in reference_fields_by_task.get(task, [])]
    protocol = {
        "schema_version": 4,
        "task": "h3_tournament",
        "tool_contract": "urn:verl:sol-h3:3",
        "tool_contracts": {
            "t2v": "urn:verl:sol-h3:3",
            "i2v": "urn:verl:sol-h3:3",
            "ref2va": "urn:verl:sol-h3-ref2va:1",
        },
        "h3_api_version": 2,
        "group_size": validate_group_size(args.group_size),
        "samples": samples,
        "source_files": {str(path): file_sha256(path) for path in [train_file, *eval_files]},
        "audio_notes": {"path": str(local_path(args.audio_notes)), "sha256": file_sha256(local_path(args.audio_notes))},
        "reference_fields": list(dict.fromkeys(fields)),
        "reference_fields_by_task": reference_fields_by_task,
        "reference_notes": [],
        "media_profile": PROFILE,
        "judge": {**JUDGE_SETTINGS, "judge_model": args.judge_model},
        "eval_judge": {**JUDGE_SETTINGS, "judge_model": args.eval_judge_model},
        "rubric": v4.INSTRUCTIONS,
        "rubrics": {"t2v": v4.INSTRUCTIONS, "i2v": v4.INSTRUCTIONS, "ref2va": rubric()},
        "instructions_versions": {
            "t2v": JUDGE_SETTINGS["instructions_version"],
            "i2v": JUDGE_SETTINGS["instructions_version"],
            "ref2va": INSTRUCTIONS_VERSION,
        },
        "routing": {
            "version": 1,
            "tools": list(TOOLS),
            "prompt_dir": str(PROMPT_DIR),
            "system_prompt_sha256": sha256(system.encode()).hexdigest(),
            "tools_sha256": sha256(json.dumps(tools, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
            "wrong_tool": "an invalid call, rejected before rendering (video_rl.invalid_call scores it)",
            "judge": "one-image rows where both tools are valid: the rubric of Gemini's intent tag; others: their own",
        },
        "renderers": RENDERERS,
        "eval_repo": str(repo),
        "dependencies": dependencies,
        "poll_interval": args.poll_interval,
        "groups_per_worker": args.groups_per_worker,
        "h3_concurrency_per_worker": args.h3_concurrency_per_worker,
        "observation_max_pixels": OBSERVATION_MAX_PIXELS,
        "eval_duration_seconds": 10,
        "eval_t2v_aspect_ratio": "16:9",
        **service,
    }
    contents = {
        split: "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in split_rows)
        for split, split_rows in rows.items()
    }
    protocol["datasets"] = {
        split: {"path": str(data_dir / f"{split}.jsonl"), "sha256": sha256(content.encode()).hexdigest()}
        for split, content in contents.items()
    }
    with run_lock(run_dir):
        for split, content in contents.items():
            path = data_dir / f"{split}.jsonl"
            if path.exists() and path.read_text() != content:
                raise ValueError(f"Prepared dataset changed: {path}")
        freeze_json(run_dir / "protocol.json", protocol)
        freeze_json(run_dir / "protocol-sha256.json", fingerprint(protocol))
        for split, content in contents.items():
            atomic_text(data_dir / f"{split}.jsonl", content)
            write_json(data_dir / f"{split}.preview.json", rows[split][0])
        freeze_json(run_dir / "tools.json", tool_config(run_dir, data_dir / "train.jsonl"))
    batch = args.check_batch_size
    train = samples["train"]
    windows = [train[i : i + batch] for i in range(0, len(train) - batch + 1, batch)]

    def kinds(window):
        return tuple(sorted(Counter(sample["routing"]["kind"] for sample in window).items()))

    summary = {
        "run_dir": str(run_dir),
        "data_dir": str(data_dir),
        "train_prompts": len(train),
        "eval_prompts": len(validation),
        "train_by_task": dict(Counter(sample["task"] for sample in train)),
        "train_by_kind": dict(Counter(sample["routing"]["kind"] for sample in train)),
        "batch_compositions": {str(k): v for k, v in Counter(kinds(w) for w in windows).items()},
        "eval_by_source": dict(Counter(f"{s['task']}/{s['source']}" for s in validation)),
        "eval_both_tools_valid": sum(len(s["routing"]["allowed_tools"]) == 2 for s in validation),
        "reference_fields_by_task": reference_fields_by_task,
        "training_judge": protocol["judge"]["judge_model"],
        "evaluation_judge": protocol["eval_judge"]["judge_model"],
        "media_files_verified": len(files),
        "routing": protocol["routing"],
        "network_requests": 0,
    }
    write_json(run_dir / "preparation-summary.json", summary)
    return summary


def add_parser(commands):
    from .config import DEFAULT_EVAL_REPO, JUDGE_SETTINGS

    parser = commands.add_parser("prepare-routing", help="Prepare the joint run whose rows offer both Sol-H3 tools")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--train-file", type=Path, required=True, help="Routing pool lines in training order")
    parser.add_argument("--eval-files", nargs="+", type=Path, required=True, help="Routing eval pool lines, in order")
    parser.add_argument("--audio-notes", type=Path, required=True, help="Recorded for provenance; already in the rows")
    parser.add_argument("--eval-repo", type=Path, default=DEFAULT_EVAL_REPO)
    parser.add_argument("--judge-model", default=JUDGE_SETTINGS["judge_model"], help="Training reward judge")
    parser.add_argument("--eval-judge-model", default="gemini-4-argon", help="Held-out evaluation judge")
    parser.add_argument("--check-batch-size", type=int, default=64)
    h3.add_arguments(parser)
    parser.add_argument("--poll-interval", type=float, default=1)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--groups-per-worker", type=int, default=4)
    parser.add_argument("--h3-concurrency-per-worker", type=int, default=16)
