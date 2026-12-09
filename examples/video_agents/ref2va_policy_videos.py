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
"""Make the policy's copies of Ref2VA reference videos.

``<sha256>.mp4`` is an H.264, upright, silent, 24-fps copy. ``--frames DIR`` then writes ``DIR/<sha256>/NNNN.jpg``,
the frames the policy actually sees (VIDEO_FPS, at most VIDEO_MAX_FRAMES): verl passes them as a frame list, so no
video decoder is needed in the training environment.

The policy samples VIDEO_FPS frames per second at up to VIDEO_MAX_PIXELS pixels (ref2va_inputs.VIDEO_*). Source
references include HEVC, MOV, 60 fps and rotated phone clips at up to 1080p; decoding them in every rollout would be
slow and decoder-dependent. The generator and the judge always receive the original files.

    python -m examples.video_agents.ref2va_policy_videos --out data/ref2va_policy_videos \\
        --ffmpeg <ffmpeg> data/ref2va_mixed_train_5555.jsonl data/ref2va_mixed_eval_200_cir.jsonl
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .ref2va_inputs import VIDEO_FPS, VIDEO_MAX_FRAMES, VIDEO_MAX_PIXELS

SCALE = (
    f"scale='if(gt(iw*ih,{VIDEO_MAX_PIXELS}),trunc(iw*sqrt({VIDEO_MAX_PIXELS}/(iw*ih))/2)*2,trunc(iw/2)*2)'"
    f":'if(gt(iw*ih,{VIDEO_MAX_PIXELS}),trunc(ih*sqrt({VIDEO_MAX_PIXELS}/(iw*ih))/2)*2,trunc(ih/2)*2)'"
)


def videos(paths):
    found = {}
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                for ref in row.get("references") or row.get("media") or []:
                    if ref["kind"] == "video":
                        found.setdefault(ref["sha256"], ref["path"])
    return found


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def transcode(ffmpeg, digest, source, out):
    target = out / f"{digest}.mp4"
    if target.exists():
        return digest, "exists"
    if sha256_file(source) != digest:
        return digest, f"source sha256 differs: {source}"
    partial = out / f".{digest}.{os.getpid()}.part.mp4"
    command = [
        ffmpeg,
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-i",
        source,
        "-an",
        "-vf",
        f"{SCALE},fps=24,format=yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-movflags",
        "+faststart",
        str(partial),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=600)
    if result.returncode or not partial.exists() or partial.stat().st_size == 0:
        partial.unlink(missing_ok=True)
        return digest, "ffmpeg failed: " + result.stderr[-400:]
    os.chmod(partial, 0o644)
    partial.replace(target)
    return digest, "made"


def extract_frames(ffmpeg, digest, copies, frames):
    """VIDEO_FPS JPEG frames of the policy copy, written to a temporary directory and renamed when complete."""
    target = frames / digest
    if target.is_dir() and any(target.glob("*.jpg")):
        return digest, "exists"
    partial = frames / f".{digest}.{os.getpid()}.part"
    partial.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg,
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-i",
        str(copies / f"{digest}.mp4"),
        "-vf",
        f"fps={VIDEO_FPS:g},format=yuvj420p",
        "-frames:v",
        str(VIDEO_MAX_FRAMES),
        "-q:v",
        "3",
        str(partial / "%04d.jpg"),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=600)
    written = sorted(partial.glob("*.jpg"))
    if result.returncode or not written:
        for path in written:
            path.unlink()
        partial.rmdir()
        return digest, "frame extraction failed: " + result.stderr[-400:]
    for path in written:
        os.chmod(path, 0o644)
    os.chmod(partial, 0o755)
    partial.rename(target)
    return digest, "made"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ffmpeg", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--frames", type=Path, help="Also write the policy's VIDEO_FPS frames here")
    parser.add_argument("datasets", nargs="+")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    todo = videos(args.datasets)
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda item: transcode(args.ffmpeg, *item, args.out), todo.items()))
    if args.frames:
        args.frames.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(args.workers) as pool:
            frame_results = list(
                pool.map(lambda digest: extract_frames(args.ffmpeg, digest, args.out, args.frames), sorted(todo))
            )
        results += [(digest, status) for digest, status in frame_results]
    failures = {digest: status for digest, status in results if status not in {"made", "exists"}}
    summary = {
        "videos": len(todo),
        "made": sum(status == "made" for _, status in results),
        "existing": sum(status == "exists" for _, status in results),
        "failures": failures,
    }
    print(json.dumps(summary, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
