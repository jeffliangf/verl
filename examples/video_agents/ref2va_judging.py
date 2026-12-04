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
"""The Ref2VA judge: labelled multi-reference requests on the frozen pairwise evaluator.

ref2va_judge/README.md specifies the request. This module builds it without changing the evaluator (option b of
the README's section 3); judge_worker.reference_media applies it to an evaluator instance.

- Manifests. A Ref2VA pair carries the user's prompt, its references ``[{label, kind, path, sha256}]`` in worker
  order and REQUEST_FORMAT. They enter judge.evaluation_signature, so every cached vote is bound to the reference
  bytes, their labels and this module's request version. The rubric is the protocol's frozen ``rubrics["ref2va"]``.
- Requests. The references follow the prompt, each introduced by its label, and the response schema is the
  validated judgment_schema.json.
- Media, as validated. Images become EXIF-upright RGB JPEGs (longest side at most 1536 px, quality 92), audio 16 kHz
  mono PCM WAV, and reference videos H.264 + AAC MP4 (long side at most 1280 px, rotation applied). Each is prepared
  once per sha256 into a cache. Reference videos keep the model's default media resolution, except the source of a
  video edit (the sample's ``edit`` flag), which takes the candidates' resolution, as R1.1 was tested. Candidates
  are sent as rendered.

Changing the layout, a preparation recipe or the schema requires a new REQUEST_FORMAT (and new cache names), so
cached votes never mix requests.
"""

import base64
import hashlib
import io
import os
import re
import shutil
import subprocess
import threading
import uuid
from pathlib import Path

from .gemini_transport import audio_mime_type

TASK = "ref2va"
REQUEST_FORMAT = "ref2va-labelled-v1"
SPEC = Path(__file__).with_name("ref2va_judge")
# Ref2VA instructions versions: rubric file and the sha256 of its text without the trailing newline.
RUBRICS = {
    "ref2va-r1": ("instructions_r1.txt", "57de1b0ad540d419a0b6e98b8cd08b70742a05e14038ea66652e5ed16181179b"),
    "ref2va-r1.1": ("instructions_r1_1.txt", "32ddace1fa0d2860326de54564061e38b8f96ec166e8640fbceee72a00b4d450"),
}
PROMPT_PREFIX = "Original generation prompt:\n"
VIDEO_A_TEXT = "Video A is the first video input and follows immediately."
REFERENCE_INTRO = (
    "Reference media given to the generator, in the order it received them. Each item is introduced by the label the "
    "prompt uses for it: [ImageN], [VideoN], [AudioN]. Some prompts instead write Image N, 图N, 图片N or @图片N for "
    "the same numbering, or give a reference a name."
)
# The validated nouns; the doubled parentheses of the video line are what was tested.
NOUNS = {
    "image": "reference image",
    "video": "reference video (with its own soundtrack, if any)",
    "audio": "reference audio",
}
# judgment_schema.json, as validated (the evaluator's own schema adds descriptions and closes the object).
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "preferred_video": {"type": "string", "enum": ["A", "B"]},
        "reason": {"type": "string"},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
    },
    "required": ["preferred_video", "reason", "confidence"],
}
IMAGE_MAX_SIDE, IMAGE_QUALITY = 1536, 92
VIDEO_MAX_SIDE = 1280
# x264's output depends on its thread count. Nine threads is what the validated preparation used (the automatic
# count on its 6-core host); pinning it makes the encode independent of the host.
X264_THREADS = "9"
FFMPEG_TIMEOUT = 600
SHA256_RE = re.compile(r"[0-9a-f]{64}")
# Cache file name tags, one per recipe; a new recipe needs a new tag.
RECIPES = {"image": ("jpeg1536q92", ".jpg"), "audio": ("pcm16k-mono", ".wav"), "video": ("h264-aac-1280", ".mp4")}
CACHE_NAME = "ref2va-judge-media"

_guard = threading.Lock()
_locks: dict[str, threading.Lock] = {}
_verified: set[tuple[str, str]] = set()


def is_ref2va(sample) -> bool:
    return sample.get("task") == TASK


def is_ref2va_pair(pair) -> bool:
    """A Ref2VA comparison; a pair claiming another request format is refused rather than judged without references."""
    if "references" not in pair and "request_format" not in pair:
        return False
    if pair.get("request_format") != REQUEST_FORMAT or not isinstance(pair.get("references"), list):
        raise ValueError(f"Unsupported Ref2VA judge request format: {pair.get('request_format')!r}")
    return True


def rubric_text(version) -> str:
    """The frozen rubric of a Ref2VA instructions version, for protocol preparation."""
    if version not in RUBRICS:
        raise ValueError(f"Unknown Ref2VA instructions version: {version!r}")
    text = (SPEC / RUBRICS[version][0]).read_text(encoding="utf-8").removesuffix("\n")
    check_rubric(version, text)
    return text


def check_rubric(version, text):
    if version not in RUBRICS:
        raise ValueError(f"Unknown Ref2VA instructions version: {version!r}")
    if not isinstance(text, str) or hashlib.sha256(text.encode()).hexdigest() != RUBRICS[version][1]:
        raise ValueError(f"The frozen Ref2VA rubric is not {version}")


def pair_fields(sample) -> dict:
    """What a Ref2VA comparison shows besides its two videos: the user's prompt and the labelled references.

    The prompt is the user's text as written (a list is joined by newlines), never the policy's rendered request.
    Labels are the user-side tags ([Image1], [Video1], [Audio1], ...), counted per kind in worker order. The
    sample's ``edit`` flag marks a row whose single reference video is the source being edited or continued; that
    video is the pair's ``edit_source``.
    """
    from .ref2va_inputs import reference_labels

    if sample.get("image") is not None:
        raise ValueError("A Ref2VA sample lists its references in media, not image")
    items = sample.get("media")
    if not isinstance(items, list):
        raise ValueError("A Ref2VA sample needs its input media list")
    edit = sample.get("edit")
    if type(edit) is not bool:
        raise ValueError("A Ref2VA sample needs its boolean edit flag")
    if edit and sum(item["kind"] == "video" for item in items) != 1:
        raise ValueError("A video-editing sample needs exactly one source video")
    references = []
    for item, entry in zip(items, reference_labels(items), strict=True):
        if not isinstance(item.get("sha256"), str) or not SHA256_RE.fullmatch(item["sha256"]):
            raise ValueError(f"A Ref2VA reference needs its sha256: {item.get('path')}")
        reference = {"label": entry["tag"], "kind": item["kind"], "path": str(item["path"]), "sha256": item["sha256"]}
        if edit and item["kind"] == "video":
            reference["edit_source"] = True
        references.append(reference)
    prompt = sample["prompt"]
    prompt = "\n".join(prompt) if isinstance(prompt, list) else prompt
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("A Ref2VA sample needs the user's prompt")
    return {"prompt": prompt, "references": references, "request_format": REQUEST_FORMAT}


def labelled_request(payload, pair, parts):
    """Insert the labelled references after the prompt of the evaluator's two-video request (README section 1)."""
    inputs = payload["input"]
    if (
        len(inputs) != 6
        or inputs[0] != {"type": "text", "text": PROMPT_PREFIX + pair["prompt"]}
        or inputs[1] != {"type": "text", "text": VIDEO_A_TEXT}
    ):
        raise RuntimeError("The evaluator's request layout changed; the Ref2VA request needs a new REQUEST_FORMAT")
    references = [{"type": "text", "text": REFERENCE_INTRO}]
    for reference, part in zip(pair["references"], parts, strict=True):
        references += [{"type": "text", "text": f"{reference['label']} ({NOUNS[reference['kind']]}):"}, part]
    return {
        **payload,
        "input": [inputs[0], *references, *inputs[1:]],
        "response_format": {**payload["response_format"], "schema": RESPONSE_SCHEMA},
    }


def inline_audio(path):
    """An inline audio handle for the evaluator's media_part on the Gemini API, which takes audio inline (checked
    2026-11-28 with gemini-3.8-flash: a 7-s WAV part was transcribed correctly at 172 audio tokens)."""
    path = Path(path)
    mime = audio_mime_type(path)
    return {"name": "", "data": base64.b64encode(path.read_bytes()).decode("ascii"), "mime_type": mime}


def media_cache_dir(protocol, directory) -> Path:
    """Run-level cache of prepared references, next to the run's provider-recovery root; else the group's own."""
    root = protocol.get("provider_recovery_root")
    return Path(root).parent / CACHE_NAME if root else Path(directory) / "judge" / CACHE_NAME


def verify_media(sample):
    """Fail as an artifact error, not a policy error, if a frozen Ref2VA reference changed."""
    for item in sample["media"]:
        _verify(Path(item["path"]), item["sha256"])


def _verify(path, digest):
    from .storage import file_sha256

    key = (str(path), digest)
    if key in _verified:
        return
    if file_sha256(path) != digest:
        raise RuntimeError(f"Frozen Ref2VA reference changed: {path}")
    with _guard:
        _verified.add(key)


def _lock(key):
    with _guard:
        return _locks.setdefault(key, threading.Lock())


def ffmpeg():
    """The pinned imageio-ffmpeg build the validated preparation used, else ffmpeg on PATH."""
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        executable = shutil.which("ffmpeg")
        if executable is None:
            raise RuntimeError("Ref2VA judging needs imageio-ffmpeg or ffmpeg on PATH") from None
        return executable


def _run_ffmpeg(arguments, source):
    try:
        subprocess.run(
            [ffmpeg(), "-nostdin", "-y", "-v", "error", "-i", str(source), *arguments],
            check=True,
            capture_output=True,
            timeout=FFMPEG_TIMEOUT,
        )
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.decode(errors="replace")[-1000:]
        raise RuntimeError(f"Cannot prepare Ref2VA reference {source}: {detail}") from None
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"Preparing Ref2VA reference {source} exceeded {FFMPEG_TIMEOUT}s") from None


def prepare_image(source, target):
    from PIL import Image, ImageOps

    # Decode by content: dataset extensions are unreliable.
    with Image.open(source) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    if max(image.size) > IMAGE_MAX_SIDE:
        scale = IMAGE_MAX_SIDE / max(image.size)
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=IMAGE_QUALITY)
    Path(target).write_bytes(buffer.getvalue())


def prepare_audio(source, target):
    # Some dataset files are MP3 inside WAV; Gemini resamples audio to 16 kHz mono anyway.
    _run_ffmpeg(["-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(target)], source)


def prepare_video(source, target):
    # ffmpeg applies rotation metadata before scaling, so the long side is measured upright.
    side = VIDEO_MAX_SIDE
    scale = f"scale='if(gt(iw,ih),min({side},iw),-2)':'if(gt(iw,ih),-2,min({side},ih))'"
    _run_ffmpeg(
        [
            *("-vf", scale, "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p"),
            *("-threads", X264_THREADS, "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(target)),
        ],
        source,
    )


PREPARE = {"image": prepare_image, "audio": prepare_audio, "video": prepare_video}


def prepared(cache, reference) -> Path:
    """The judge-ready copy of one reference, prepared once per sha256 and recipe.

    Concurrent workers may both prepare a missing file; each writes a private temporary file and renames it into
    place atomically, so readers never see a partial file. No file locks are taken: the cache lives on the run's
    shared file system, where many-thread flock() can hang the NFS lock manager.
    """
    kind, digest = reference["kind"], reference["sha256"]
    source = Path(reference["path"])
    _verify(source, digest)
    tag, suffix = RECIPES[kind]
    target = Path(cache) / kind / f"{digest}.{tag}{suffix}"
    with _lock(str(target)):
        if target.is_file() and target.stat().st_size > 0:
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.stem}.{uuid.uuid4().hex}{suffix}")
        try:
            PREPARE[kind](source, temporary)
            if not temporary.stat().st_size:
                raise RuntimeError(f"Preparing Ref2VA reference {source} produced an empty file")
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    return target
