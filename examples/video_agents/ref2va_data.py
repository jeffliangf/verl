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
"""Prepare the joint T2V + I2V + Ref2VA run.

T2V and I2V rows go through ``mixed_data.normalize_sources`` unchanged, so their samples, requests and ``sol_h3``
tool are byte-identical to the T2V/I2V-only runs. Ref2VA rows (``task: ref2va``) get the ``sol_h3_ref2va`` tool,
their own request rendering (``ref2va_inputs.request_text``), their per-row target, and the Ref2VA rubric. The
training order interleaves the two sources one to one, so every 32-row batch holds 8 T2V, 8 I2V and 16 Ref2VA rows
when both inputs alternate their own halves. With ``--ref2va-only`` the run trains and evaluates on the Ref2VA rows
alone, in file order (16 generation and 16 editing rows per 32-row batch).
"""

import json
from collections import Counter
from hashlib import sha256
from math import isfinite
from pathlib import Path

from . import h3
from .h3_request import canvas_size
from .ref2va_inputs import (
    KINDS,
    MAX_BODY_BYTES,
    RATIOS,
    frame_count,
    is_edit,
    ordered_references,
    reference_labels,
    request_text,
    states_target,
)
from .storage import atomic_text, file_sha256, read_jsonl, write_json

REFERENCE_COLUMNS = ("h3_context_ir_h3_smd_ref2va_video", "best_of_4_h3_context_ir_h3_smd_ref2va_video")
PROVENANCE = "h3_smd_ref2va_provenance"
RECORDS = dict(zip(REFERENCE_COLUMNS, ("cir", "best_of_4"), strict=True))
RUBRIC_PATH = Path(__file__).resolve().parent / "ref2va_judge/instructions_r1_1.txt"
RUBRIC_SHA256 = "32ddace1fa0d2860326de54564061e38b8f96ec166e8640fbceee72a00b4d450"
INSTRUCTIONS_VERSION = "ref2va-r1.1"
TOOL_CONTRACT = "urn:verl:sol-h3-ref2va:1"
# Sol-H3 API.md#ref2va admission limits, as advertised by the gateway's /healthz api.ref2va.
MAX_BY_KIND = {"image": 9, "video": 3, "audio": 3}
MAX_REFERENCES = 12
CLIP_SECONDS = (2.0, 15.083333)
MAX_MEDIA_BYTES = 64 * 2**20
OUTPUT_FORMAT = {
    "fps": 24,
    "video_codec": "avc1",
    "audio_codec": "mp4a",
    "audio_sample_rate": 32000,
    "audio_channels": 2,
}


def rubric():
    """R1.1, checked against the sha256 it was validated with (text without its trailing newline)."""
    text = RUBRIC_PATH.read_text(encoding="utf-8").rstrip("\n")
    if sha256(text.encode()).hexdigest() != RUBRIC_SHA256:
        raise ValueError("The Ref2VA rubric differs from the validated R1.1 text")
    return text


def load_notes(path):
    """Audio notes keyed by reference sha256 (later lines win)."""
    notes = {}
    for row in read_jsonl(Path(path)):
        notes[row["sha256"]] = row["note"]
    return notes


def policy_videos(directory):
    """The policy's view of each reference video: its frames at ref2va_inputs.VIDEO_FPS, DIR/<sha256>/NNNN.jpg."""
    return {
        path.name: sorted(str(frame) for frame in path.glob("*.jpg"))
        for path in Path(directory).iterdir()
        if path.is_dir() and len(path.name) == 64 and any(path.glob("*.jpg"))
    }


def sounding(ref):
    return ref["kind"] == "audio" or (ref["kind"] == "video" and (ref.get("measured") or {}).get("has_audio"))


def check_media(row):
    """Reject rows the Ref2VA worker would not admit; the body must also fit the gateway limit."""
    refs = ordered_references(row["references"])
    counts = Counter(ref["kind"] for ref in refs)
    if len(refs) > MAX_REFERENCES or any(counts[kind] > limit for kind, limit in MAX_BY_KIND.items()):
        raise ValueError(f"Too many references for Ref2VA: {row['id']}")
    if counts["audio"] and not (counts["image"] or counts["video"]):
        raise ValueError(f"Ref2VA audio needs an image or video beside it: {row['id']}")
    total, seconds = 0, Counter()
    for ref in refs:
        if ref["kind"] not in KINDS or not isinstance(ref.get("sha256"), str) or len(ref["sha256"]) != 64:
            raise ValueError(f"Invalid Ref2VA reference: {row['id']}")
        size = Path(ref["path"]).stat().st_size
        if size > MAX_MEDIA_BYTES:
            raise ValueError(f"Ref2VA reference exceeds 64 MiB: {row['id']}")
        total += 4 * ((size + 2) // 3) + 64
        if ref["kind"] != "image":
            length = (ref.get("measured") or {}).get("duration_seconds")
            if not isinstance(length, int | float) or not CLIP_SECONDS[0] <= length <= CLIP_SECONDS[1] + 0.05:
                raise ValueError(f"Ref2VA clip length outside 2-15 s: {row['id']}")
            seconds[ref["kind"]] += length
    if any(value > CLIP_SECONDS[1] + 0.05 for value in seconds.values()):
        raise ValueError(f"Ref2VA clips exceed 15 s per kind: {row['id']}")
    if total + 32 * 1024 > MAX_BODY_BYTES:
        raise ValueError(f"Ref2VA request body would exceed 128 MiB: {row['id']}")
    return refs


def edit_target(row):
    """Video-editing rows keep their single source video's length and nearest ratio."""
    videos = [ref for ref in row["references"] if ref["kind"] == "video"]
    if len(videos) != 1:
        raise ValueError(f"An editing row needs exactly one source video: {row['id']}")
    measured = videos[0]["measured"]
    ratio = measured["width"] / measured["height"]
    nearest = min(RATIOS, key=lambda r: abs(ratio - int(r.split(":")[0]) / int(r.split(":")[1])))
    if frame_count(row["target"]["duration_seconds"]) != frame_count(min(15, max(4, measured["duration_seconds"]))) or (
        row["target"]["aspect_ratio"] != nearest
    ):
        raise ValueError(f"Editing target differs from its source video: {row['id']}")


def normalize(paths, *, notes, video_paths):
    """Ref2VA samples with the policy's rendered request and observation media."""
    samples, rows, seen = [], [], set()
    for path in paths:
        path = Path(path).expanduser().resolve()
        source_rows = read_jsonl(path)
        if not source_rows:
            raise ValueError(f"Empty Ref2VA dataset: {path}")
        for line, row in enumerate(source_rows, 1):
            if row.get("task") != "ref2va":
                raise ValueError(f"Expected a Ref2VA row at {path}:{line}")
            if any(not isinstance(row.get(k), str) or not row[k].strip() for k in ("id", "prompt", "source")):
                raise ValueError(f"Missing nonempty id/prompt/source at {path}:{line}")
            if row["id"] in seen:
                raise ValueError(f"Duplicate sample ID: {row['id']}")
            seen.add(row["id"])
            target = row.get("target")
            if not isinstance(target, dict) or set(target) != {"aspect_ratio", "duration_seconds"}:
                raise ValueError(f"Ref2VA rows need a duration and aspect target: {row['id']}")
            frame_count(target["duration_seconds"])
            if target["aspect_ratio"] not in RATIOS:
                raise ValueError(f"Unsupported Ref2VA aspect ratio: {row['id']}")
            refs = check_media(row)
            stated = states_target(row)
            edit = is_edit(row)
            if edit:
                edit_target(row)
            missing = [
                ref["path"]
                for ref in refs
                if sounding(ref)
                and ref["sha256"] not in notes
                and not (row.get("audio_note") and ref["kind"] == "video")
            ]
            if missing:
                raise ValueError(f"Missing audio notes for {row['id']}: {missing[:3]}")
            absent = [ref["path"] for ref in refs if ref["kind"] == "video" and ref["sha256"] not in video_paths]
            if absent:
                raise ValueError(f"Missing policy video copies for {row['id']}: {absent[:3]}")
            text, images, videos = request_text(row, notes, video_paths)
            sample = {
                "id": row["id"],
                "task": "ref2va",
                "prompt": row["prompt"],
                "request": text,
                "source": row["source"],
                "image": None,
                "media": [
                    {key: ref[key] for key in ("kind", "path", "sha256", "measured") if key in ref} for ref in refs
                ],
                "observation": {"images": images, "videos": videos},
                "target": dict(target),
                "target_stated": stated,
                "edit": edit,
                "labels": [
                    {key: entry[key] for key in ("tag", "label", "soundtrack") if key in entry}
                    for entry in reference_labels(refs)
                ],
                "provenance": {"file": str(path), "line": line, "original_id": row["id"]},
            }
            if row.get("audio_note"):
                sample["audio_note"] = row["audio_note"]
            if isinstance(row.get("tags"), dict):
                sample["tags"] = row["tags"]
            samples.append(sample)
            rows.append(row)
    return samples, rows


def reference(sample, row, field, probe):
    """A Context-IR + SMD Ref2VA render (seed 42) or the judged best of four, checked against its provenance."""
    information = row.get(PROVENANCE)
    record = information.get(RECORDS[field]) if isinstance(information, dict) else None
    if not isinstance(row.get(field), str) or not row[field].strip() or not isinstance(record, dict):
        raise ValueError(f"Missing reference: {sample['id']}/{field}")
    path = Path(row[field]).expanduser().resolve()
    digest = file_sha256(path)
    if Path(record.get("path", "")).expanduser().resolve() != path or record.get("sha256") != digest:
        raise ValueError(f"Reference differs from its recorded video: {sample['id']}/{field}")
    media = probe(path)
    video = media.get("video") or {}
    frames = frame_count(sample["target"]["duration_seconds"])
    width, height = canvas_size(*map(int, sample["target"]["aspect_ratio"].split(":")))
    if video.get("frames") != frames or (video.get("width"), video.get("height")) != (width, height):
        raise ValueError(f"Reference does not answer its row's target: {sample['id']}/{field}")
    output = h3.media_profile(media, duration=frames / 24)
    if any(output.get(key) != value for key, value in OUTPUT_FORMAT.items()):
        raise ValueError(f"Reference media format differs from H3 output: {sample['id']}/{field}")
    recipe = {"best_of": 4 if RECORDS[field] == "best_of_4" else 1, "renderer": information.get("renderer")}
    if recipe["best_of"] == 4:
        recipe.update({key: record.get(key) for key in ("judge", "rubric", "seed", "tie_break")})
    return {"path": str(path), "sha256": digest, "media": media, "recipe": recipe}


def interleave(paired, ref2va):
    """One T2V/I2V row, then one Ref2VA row, until the paired file ends.

    Both inputs must alternate their own halves from the first row (T2V/I2V and generation/editing), so each run of
    32 rows from the start holds 8 T2V, 8 I2V and 16 Ref2VA rows (8 generation, 8 editing).
    """
    tasks = [s["task"] for s in paired]
    if tasks[0] != "t2v" or any(a == b for a, b in zip(tasks, tasks[1:], strict=False)):
        raise ValueError("The T2V/I2V training rows must alternate, starting with T2V")
    halves = [s["edit"] for s in ref2va]
    if halves[0] is not False or any(a == b for a, b in zip(halves, halves[1:], strict=False)):
        raise ValueError("The Ref2VA training rows must alternate generation and editing, starting with generation")
    count = min(len(paired), len(ref2va))
    return [row for pair in zip(paired[:count], ref2va[:count], strict=True) for row in pair]


def ref2va_only(ref2va):
    """The Ref2VA rows alone, in file order, for a run without T2V/I2V rows.

    The input must alternate generation and editing from the first row, so each 32-row batch from the start holds
    16 generation and 16 editing rows.
    """
    halves = [s["edit"] for s in ref2va]
    if not halves or halves[0] is not False or any(a == b for a, b in zip(halves, halves[1:], strict=False)):
        raise ValueError("The Ref2VA training rows must alternate generation and editing, starting with generation")
    return list(ref2va)


def check_media_splits(train, validation):
    """No Ref2VA eval reference media may appear in training."""
    train_media = {m["sha256"] for s in train if s["task"] == "ref2va" for m in s["media"]}
    overlap = train_media & {m["sha256"] for s in validation if s["task"] == "ref2va" for m in s["media"]}
    if overlap:
        raise ValueError(f"Train/evaluation overlap by Ref2VA reference media: {len(overlap)}")


def prepare(args):
    """Freeze the joint experiment offline: rows, tools, rubrics and every evaluation baseline."""
    from .config import JUDGE_SETTINGS
    from .judge import EXTERNAL_FILES
    from .judge_worker import supports_reference_images
    from .mixed_data import (
        CONTEXT_IR_COLUMNS,
        OBSERVATION_MAX_PIXELS,
        benchmark_request,
        check_splits,
        keeps_own_request,
        normalize_sources,
    )
    from .mixed_references import reference_inventory
    from .rl import CONFIG_DIR, local_path
    from .storage import load_external, read_json
    from .tournament import validate_group_size

    only = bool(getattr(args, "ref2va_only", False))
    paired_args = (args.paired_train_file, args.paired_eval_datasets, args.reference_columns)
    if only and any(paired_args):
        raise ValueError("A Ref2VA-only run takes no T2V/I2V train file, evaluation sets or reference columns")
    if not only and not all(paired_args):
        raise ValueError("A joint run needs the T2V/I2V train file, evaluation sets and reference columns")
    paired_train = None if only else local_path(args.paired_train_file)
    ref_train = local_path(args.ref2va_train_file)
    paired_evals = [local_path(p) for p in args.paired_eval_datasets or ()]
    ref_eval = local_path(args.ref2va_eval_dataset)
    sources = [*([] if only else [paired_train]), ref_train, *paired_evals, ref_eval]
    combined, data_dir, run_dir = map(local_path, (args.combined_file, args.data_dir, args.run_dir))
    if combined in sources or combined.is_relative_to(run_dir):
        raise ValueError("The combined output must be separate from sources and run artifacts")
    notes = load_notes(local_path(args.audio_notes))
    video_paths = policy_videos(local_path(args.policy_videos))
    ref2va, _ = normalize(
        [ref_train],
        notes=notes,
        video_paths=video_paths,
    )
    if only:
        train = ref2va_only(ref2va)
        paired_validation, paired_rows = [], []
    else:
        paired, _ = normalize_sources([paired_train])
        train = interleave(paired, ref2va)
        paired_validation, paired_rows = normalize_sources(paired_evals)
    ref_validation, ref_rows = normalize([ref_eval], notes=notes, video_paths=video_paths)
    check_splits(train, paired_validation + ref_validation)
    check_media_splits(train, ref_validation)
    if not isfinite(args.poll_interval) or args.poll_interval <= 0:
        raise ValueError("Polling interval must be positive and finite")
    if min(args.groups_per_worker, args.h3_concurrency_per_worker) < 1:
        raise ValueError("Worker concurrency must be positive")
    repo = local_path(args.eval_repo)
    dependencies = {relative: file_sha256(repo / relative) for relative in EXTERNAL_FILES}
    if not supports_reference_images(load_external(repo / "scripts/run_gemini_pairwise_eval.py")):
        raise ValueError("The joint run requires an evaluator with reference_image and image upload support")
    v4 = load_external(repo / "scripts/build_pairwise_manifest.py")
    if v4.INSTRUCTIONS_VERSION != JUDGE_SETTINGS["instructions_version"]:
        raise ValueError("Expected the existing v4 Gemini rubric")
    probe = load_external(repo / "bestofn/normalize.py").probe
    columns = tuple(args.reference_columns or ())
    if not only:
        if not columns or not set(columns) <= set(CONTEXT_IR_COLUMNS):
            raise ValueError("T2V/I2V evaluation uses the Context-IR reference columns")
        paired_validation = reference_inventory(paired_validation, paired_rows, probe, columns=columns)
        paired_validation = [
            sample if keeps_own_request(sample) else benchmark_request(sample, row)
            for sample, row in zip(paired_validation, paired_rows, strict=True)
        ]
    ref_validation = [
        {**sample, "references": {field: reference(sample, row, field, probe) for field in REFERENCE_COLUMNS}}
        for sample, row in zip(ref_validation, ref_rows, strict=True)
    ]
    validation = paired_validation + ref_validation
    reference_fields_by_task = {}
    for sample in validation:
        fields = list(sample["references"])
        if reference_fields_by_task.setdefault(sample["task"], fields) != fields:
            raise ValueError(f"Every {sample['task']} evaluation sample must have the same reference columns")
    profile = {
        "width": 1344,
        "height": 768,
        "fps": 24,
        "video_codec": "avc1",
        "audio_codec": "mp4a",
        "audio_sample_rate": 32000,
        "audio_channels": 2,
    }
    service = h3.configuration(args.h3_endpoints, profile, None, args.h3_token_file)
    if len(service["h3_endpoints"]) != 1:
        raise ValueError("The joint run uses one Sol-H3 gateway, which routes each task to its own pool")
    for key in ("duration", "seed", "width", "height"):
        service["h3"].pop(key)
    r11 = rubric()
    protocol = {
        "schema_version": 4,
        "task": "h3_tournament",
        "tool_contract": "urn:verl:sol-h3:3",
        "tool_contracts": {"t2v": "urn:verl:sol-h3:3", "i2v": "urn:verl:sol-h3:3", "ref2va": TOOL_CONTRACT},
        "h3_api_version": 2,
        "group_size": validate_group_size(args.group_size),
        "samples": {"train": train, "val": validation},
        "source_files": {str(p): file_sha256(p) for p in sources},
        "audio_notes": {"path": str(local_path(args.audio_notes)), "sha256": file_sha256(local_path(args.audio_notes))},
        "reference_fields": [*columns, *REFERENCE_COLUMNS],
        "reference_fields_by_task": reference_fields_by_task,
        "reference_notes": [],
        "media_profile": profile,
        "judge": {**JUDGE_SETTINGS, "judge_model": args.judge_model},
        "eval_judge": {**JUDGE_SETTINGS, "judge_model": args.eval_judge_model},
        "rubric": v4.INSTRUCTIONS,
        "rubrics": {"t2v": v4.INSTRUCTIONS, "i2v": v4.INSTRUCTIONS, "ref2va": r11},
        "instructions_versions": {
            "t2v": JUDGE_SETTINGS["instructions_version"],
            "i2v": JUDGE_SETTINGS["instructions_version"],
            "ref2va": INSTRUCTIONS_VERSION,
        },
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
    contents = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in train)
    if combined.exists() and combined.read_text() != contents:
        raise ValueError(f"Combined dataset changed; choose a new output: {combined}")
    from .rl import save_prepared

    tools = {
        "paired": read_json(CONFIG_DIR / "sol_h3_unified_tool.json"),
        "ref2va": read_json(CONFIG_DIR / "sol_h3_ref2va_tool.json"),
    }
    if tools["ref2va"]["function"]["parameters"].get("$id") != TOOL_CONTRACT:
        raise ValueError("The Ref2VA tool schema must declare " + TOOL_CONTRACT)
    summary = save_prepared(args, protocol, tools)
    atomic_text(combined, contents)
    batch = args.check_batch_size
    windows = [train[i : i + batch] for i in range(0, len(train) - batch + 1, batch)]
    compositions = Counter(
        tuple(sorted(Counter(s["task"] + ("/edit" if s.get("edit") else "") for s in w).items())) for w in windows
    )
    summary.update(
        combined_file=str(combined),
        train_by_task=dict(Counter(s["task"] for s in train)),
        train_ref2va_by_source=dict(Counter(s["source"] for s in train if s["task"] == "ref2va")),
        batch_compositions={str(k): v for k, v in compositions.items()},
        eval_by_task=dict(Counter(s["task"] for s in validation)),
        eval_by_source=dict(Counter(f"{s['task']}/{s['source']}" for s in validation)),
        reference_fields_by_task=reference_fields_by_task,
        training_judge=protocol["judge"]["judge_model"],
        evaluation_judge=protocol["eval_judge"]["judge_model"],
        ref2va_rubric_sha256=RUBRIC_SHA256,
        tool_sha256={name: sha256(json.dumps(t, sort_keys=True).encode()).hexdigest() for name, t in tools.items()},
        videos_per_evaluation=len(validation),
        judgments_per_evaluation=2 * sum(len(s["references"]) for s in validation),
    )
    write_json(run_dir / "preparation-summary.json", summary)
    return summary


def add_parser(commands):
    from .config import DEFAULT_EVAL_REPO, JUDGE_SETTINGS
    from .mixed_data import CONTEXT_IR_COLUMNS

    parser = commands.add_parser("prepare-joint", help="Prepare the joint T2V + I2V + Ref2VA RL run offline")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--combined-file", type=Path, required=True)
    parser.add_argument(
        "--ref2va-only",
        action="store_true",
        help="Train and evaluate on the Ref2VA rows alone, in file order; omit every T2V/I2V argument",
    )
    parser.add_argument("--paired-train-file", type=Path, help="Alternating T2V/I2V rows (joint runs)")
    parser.add_argument("--ref2va-train-file", type=Path, required=True, help="Alternating generation/editing rows")
    parser.add_argument("--paired-eval-datasets", nargs="+", type=Path, help="T2V/I2V evaluation sets (joint runs)")
    parser.add_argument("--ref2va-eval-dataset", type=Path, required=True)
    parser.add_argument("--audio-notes", type=Path, required=True)
    parser.add_argument("--policy-videos", type=Path, required=True)
    parser.add_argument("--reference-columns", nargs="+", choices=CONTEXT_IR_COLUMNS, help="T2V/I2V eval columns")
    parser.add_argument("--eval-repo", type=Path, default=DEFAULT_EVAL_REPO)
    parser.add_argument("--judge-model", default=JUDGE_SETTINGS["judge_model"], help="Training reward judge")
    parser.add_argument("--eval-judge-model", default="gemini-4-argon", help="Held-out evaluation judge")
    parser.add_argument("--check-batch-size", type=int, default=32)
    h3.add_arguments(parser)
    parser.add_argument("--poll-interval", type=float, default=1)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--groups-per-worker", type=int, default=4)
    parser.add_argument("--h3-concurrency-per-worker", type=int, default=16)
