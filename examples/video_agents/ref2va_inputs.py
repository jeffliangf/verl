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
"""Ref2VA inputs shared by the tool study, data preparation and the RL executor.

A Ref2VA row carries ``references`` (images, then videos, then audio, each with ``kind``, ``path``, ``sha256`` and
``measured``), a ``target`` ({aspect_ratio, duration_seconds}) and the user's ``prompt``. The Ref2VA worker
(Sol-H3 API.md#ref2va) numbers references per kind in request order: images are ``<Picture n>``, videos
``<Video k>`` and audio files ``<Audio j>``; a video with sound also takes the next ``<Audio j>`` for its
soundtrack, so with [video with sound, audio file] the file is ``<Audio 2>``. Labels are always derived from the
reference order, never stored.

The policy sees the user's text verbatim plus a reference list that maps each user-side tag ([Image1], ...) to the
worker label, with images and videos inline as vision inputs. Qwen cannot hear, so sound arrives as text notes.
"""

import base64
import re

KINDS = ("image", "video", "audio")
USER_TAG = {"image": "Image", "video": "Video", "audio": "Audio"}
RATIOS = ("21:9", "16:9", "4:3", "1:1", "3:4", "9:16")
MIN_FRAMES, MAX_FRAMES = 107, 362
FRAME_COUNTS = tuple(range(MIN_FRAMES, MAX_FRAMES + 1, 17))
SECTIONS = (
    "subject_definitions",
    "summary",
    "retention_analysis",
    "detailed_description",
    "overall_soundscape",
    "non_diegetic_music",
)
# Policy observation budget (2026-12-07): a reference image gets the I2V first frame's budget, at most 576 vision
# tokens (32x32 pixels per token for Qwen3-VL), and a reference video is sampled at 1 fps with frames of the same
# pixel budget (1024x576 for 16:9), at most 15 frames. Qwen3-VL merges each pair of frames into one block, so at 1 fps
# one block of up to 576 tokens covers 2 s. Before: 401,408-pixel images (~364 tokens), 2-fps 640x360 frames, 30 max.
IMAGE_MAX_PIXELS = 589_824
VIDEO_MAX_PIXELS = 589_824
VIDEO_FPS = 1.0
VIDEO_MAX_FRAMES = 15

LABEL_RE = re.compile(r"<(Picture|Video|Audio)\s*(\d+)>")
SHOT_TIME_RE = re.compile(r"\[Shot\s*(\d+)\]\s*At\s*(\d{1,2}):(\d{2})(?:[.:](\d{1,3}))?")
DIALOGUE_RE = re.compile(r"<d>.*?</d>", re.S)
CJK_RE = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯]")
# The user's own reference tags. H3 binds only <Picture n>/<Video n>/<Audio n>; any of these left in a prompt is
# unbound text.
USER_TAG_RE = re.compile(
    r"\[\s*(?:Image|Img|Video|Audio|Picture|Pic)\s*\d+\s*\]"
    r"|@\s*(?:图片|图|视频|音频|image|img|video|audio)\s*\d+"
    r"|(?:图片|视频|音频)\s*\d+",
    re.I,
)


def frame_count(duration):
    """The Ref2VA worker's 17n+5 grid at 24 fps: 4..15 s resolve to 107..362 frames."""
    if type(duration) not in (int, float) or not 4 <= duration <= 15:
        raise ValueError("Ref2VA duration must be a number from 4 through 15 seconds")
    frames = round(duration * 24)
    frames += (5 - frames) % 17
    if not MIN_FRAMES <= frames <= MAX_FRAMES:
        raise ValueError("Ref2VA duration must resolve to 107-362 frames at 24 fps")
    return frames


def media(row):
    """A row's input media in worker order.

    Source files call them ``references``; prepared samples use ``media`` because there ``references`` names the
    evaluation baseline videos.
    """
    value = row["media"] if "media" in row else row["references"]
    if not isinstance(value, list):
        raise ValueError("Ref2VA rows need a list of input media")
    return value


def ordered_references(references):
    """Check the worker order (images, then videos, then audio) and return the list unchanged."""
    ranks = [KINDS.index(ref["kind"]) for ref in references]
    if not references or ranks != sorted(ranks):
        raise ValueError("Ref2VA references must be nonempty and ordered images, videos, audio")
    return references


def reference_labels(references):
    """One entry per reference: its user-side tag, worker label and, for a video with sound, its soundtrack label."""
    tags = dict.fromkeys(KINDS, 0)
    worker = {"Picture": 0, "Video": 0, "Audio": 0}
    entries = []
    for ref in ordered_references(references):
        kind = ref["kind"]
        tags[kind] += 1
        entry = {"kind": kind, "tag": f"[{USER_TAG[kind]}{tags[kind]}]", "index": tags[kind]}
        if kind == "image":
            worker["Picture"] += 1
            entry["label"] = f"<Picture {worker['Picture']}>"
        elif kind == "video":
            worker["Video"] += 1
            entry["label"] = f"<Video {worker['Video']}>"
            if (ref.get("measured") or {}).get("has_audio"):
                worker["Audio"] += 1
                entry["soundtrack"] = f"<Audio {worker['Audio']}>"
        else:
            worker["Audio"] += 1
            entry["label"] = f"<Audio {worker['Audio']}>"
        entries.append(entry)
    return entries


def table_labels(references):
    """Every worker label a prompt may use for these references."""
    labels = set()
    for entry in reference_labels(references):
        labels.add(entry["label"])
        if "soundtrack" in entry:
            labels.add(entry["soundtrack"])
    return labels


def note_text(note):
    """Render an audio note ({voice?, speech, music, sound_effects, ambience}) as one line of text."""
    if not note:
        return ""
    parts = []
    if note.get("voice"):
        parts.append("voice: " + str(note["voice"]).strip())
    speech = []
    for line in note.get("speech") or []:
        text = str(line.get("text") or "").strip()
        if not text:
            continue
        who = str(line.get("speaker") or "a speaker").strip()
        if line.get("on_camera") is True:
            who += " (on camera)"
        elif line.get("on_camera") is False:
            who += " (off camera)"
        start = line.get("start_s")
        when = f" at {start:.1f} s" if isinstance(start, int | float) and not isinstance(start, bool) else ""
        speech.append(f'{who}{when}: "{text}"')
    if speech:
        parts.append("speech: " + "; ".join(speech))
    for key, name in (("music", "music"), ("ambience", "ambience")):
        value = str(note.get(key) or "").strip()
        if value and value.lower() not in {"none", "n/a", "no music", "-"}:
            parts.append(f"{name}: {value}")
    effects = [str(effect).strip() for effect in note.get("sound_effects") or [] if str(effect).strip()]
    if effects:
        parts.append("sound effects: " + "; ".join(effects))
    # Notes often end their fields with a full stop; strip it so joining does not double it.
    return ". ".join(part.rstrip(" .") for part in parts) + "." if parts else "no speech, music or notable sound"


def _seconds(value):
    return f"{value:.0f}" if float(value).is_integer() else f"{value:g}"


def target_phrase(target):
    """'a 7-second 16:9 video' (or 'an 8-second ...') from a row target."""
    seconds = _seconds(target["duration_seconds"])
    article = "an" if seconds.startswith(("8", "11", "18")) else "a"
    return f"{article} {seconds}-second {target['aspect_ratio']} video"


EDIT_SOURCES = frozenset({"v2v_edit_synth_v2", "aa_video_editing"})


def is_edit(row):
    """A video-editing row: its single reference video is the source being edited or continued."""
    if "edit" in row:
        return bool(row["edit"])
    return row.get("source") in EDIT_SOURCES


def states_target(row):
    """Whether the request states the output length and shape.

    Every Ref2VA request states its target, as Context-IR's API takes duration and ratio explicitly, so a call is
    checked only against what the request says. (An "extend the scene by 4 seconds" edit of a 7-second clip has no
    single implied length otherwise.) Prepared rows record this as ``target_stated``.
    """
    if "target_stated" in row:
        return bool(row["target_stated"])
    return True


def request_text(row, notes=None, video_paths=None):
    """The policy's user message and its vision inputs, in placeholder order.

    ``notes`` maps a reference sha256 to its audio note. Editing rows carry their source soundtrack note in
    ``row["audio_note"]``. ``video_paths`` maps a reference video's sha256 to the policy's copy: a small H.264
    file, or a list of its VIDEO_FPS frames (what training uses). The generator always receives the original file.
    Returns (text with <image>/<video> placeholders, images, videos) in the verl dataset format (dicts with the
    observation budget).
    """
    notes = dict(notes or {})
    references = media(row)
    entries = reference_labels(references)
    if row.get("audio_note") and sum(ref["kind"] == "video" for ref in references) == 1:
        video = next(ref for ref in references if ref["kind"] == "video")
        notes.setdefault(video["sha256"], row["audio_note"])
    lines, images, videos = [], [], []
    plural = len(references) > 1
    lines.append("References, in the order the generator receives them:" if plural else "Reference:")
    for ref, entry in zip(references, entries, strict=True):
        measured = ref.get("measured") or {}
        if ref["kind"] == "image":
            lines.append(f"{entry['tag']} = {entry['label']}: image, {measured['width']}x{measured['height']} <image>")
            images.append({"image": ref["path"], "max_pixels": IMAGE_MAX_PIXELS})
        elif ref["kind"] == "video":
            sound = f", with sound; its soundtrack is {entry['soundtrack']}" if "soundtrack" in entry else ", silent"
            lines.append(
                f"{entry['tag']} = {entry['label']}: video, {measured['width']}x{measured['height']}, "
                f"{measured['duration_seconds']:.2f} s{sound} <video>"
            )
            copy = (video_paths or {}).get(ref["sha256"], ref["path"])
            if isinstance(copy, list):
                # Pre-extracted VIDEO_FPS frames: verl's frame-list path needs no video decoder.
                videos.append({"video": list(copy), "sample_fps": VIDEO_FPS, "max_pixels": VIDEO_MAX_PIXELS})
            else:
                videos.append(
                    {"video": copy, "fps": VIDEO_FPS, "max_pixels": VIDEO_MAX_PIXELS, "max_frames": VIDEO_MAX_FRAMES}
                )
            if "soundtrack" in entry and notes.get(ref["sha256"]):
                lines.append(f"  Sound of {entry['tag']} (you cannot hear it): {note_text(notes[ref['sha256']])}")
        else:
            lines.append(f"{entry['tag']} = {entry['label']}: audio, {measured['duration_seconds']:.2f} s")
            if notes.get(ref["sha256"]):
                lines.append(f"  Sound of {entry['tag']} (you cannot hear it): {note_text(notes[ref['sha256']])}")
    if plural or images:
        lines.append(
            "The request may also write Image 1, 图1, 图片1 or @图片1 for [Image1], and likewise for videos and audio."
        )
    what = "these references" if plural else "this reference"
    if states_target(row):
        instruction = f"Make {target_phrase(row['target'])} from {what}, following this request:"
    else:
        instruction = f"Make a video from {what}, following this request:"
    text = "\n".join(lines) + "\n\n" + instruction + "\n\n" + row["prompt"].strip()
    return text, images, videos


def named_references(row):
    """Entries the user's text refers to by tag (any spelling of its number), for the coverage check."""
    text = row["prompt"]
    named = []
    for entry in reference_labels(media(row)):
        n = entry["index"]
        noun = {"image": r"(?:Image|Img|Picture|图片|图)", "video": r"(?:Video|视频)", "audio": r"(?:Audio|音频)"}
        word = noun[entry["kind"]]
        pattern = rf"(?:\[\s*{word}\s*{n}\s*\]|@\s*{word}\s*{n}(?!\d)|{word}\s*{n}(?!\d))"
        if re.search(pattern, text, re.I):
            named.append(entry)
    return named


def section_order(prompt):
    """Positions of the six section headers at line starts, or None for a missing one."""
    return [(match.start() if (match := re.search(rf"(?m)^\s*{name}\s*:", prompt)) else None) for name in SECTIONS]


def check_prompt(row, prompt):
    """Prompt-level checks, applicable to any rewrite (policy or Context-IR) of a Ref2VA row."""
    allowed = table_labels(media(row))
    used = {f"<{kind} {int(n)}>" for kind, n in LABEL_RE.findall(prompt)}
    unknown = sorted(used - allowed)
    user_tags = sorted({match.group(0) for match in USER_TAG_RE.finditer(DIALOGUE_RE.sub(" ", prompt))})
    positions = section_order(prompt)
    present = [p for p in positions if p is not None]
    duration = frame_count(row["target"]["duration_seconds"]) / 24
    times = []
    for _, minutes, seconds, fraction in SHOT_TIME_RE.findall(prompt):
        times.append(int(minutes) * 60 + int(seconds) + (int(fraction.ljust(3, "0")) / 1000 if fraction else 0))
    outside = DIALOGUE_RE.sub(" ", prompt)
    named = named_references(row)
    unused_named = [entry["tag"] for entry in named if entry["label"] not in used]
    return {
        "labels_in_table": not unknown,
        "unknown_labels": unknown,
        "no_user_tags": not user_tags,
        "user_tags": user_tags,
        "sections_in_order": len(present) == len(SECTIONS) and present == sorted(present),
        "missing_sections": [name for name, p in zip(SECTIONS, positions, strict=True) if p is None],
        "named_references_used": not unused_named,
        "unused_named": unused_named,
        "timestamps_within": all(t < duration for t in times),
        "last_cut_seconds": max(times) if times else None,
        "cjk_outside_dialogue": len(CJK_RE.findall(outside)),
        "chars": len(prompt),
    }


HARD_PROMPT_RULES = ("labels_in_table", "no_user_tags")


def check_call(row, arguments):
    """Hard and logged checks of one parsed sol_h3_ref2va call against its row (schema is checked separately)."""
    target = arguments.get("target") or {}
    expected_frames = frame_count(row["target"]["duration_seconds"])
    try:
        frames = frame_count(target.get("duration_seconds"))
    except ValueError:
        frames = None
    result = check_prompt(row, str(arguments.get("prompt") or ""))
    result["duration_correct"] = frames == expected_frames
    result["aspect_correct"] = target.get("aspect_ratio") == row["target"]["aspect_ratio"]
    result["emitted_frames"] = frames
    result["expected_frames"] = expected_frames
    result["hard_valid"] = (
        result["duration_correct"] and result["aspect_correct"] and all(result[rule] for rule in HARD_PROMPT_RULES)
    )
    return result


def sniff(data):
    """MIME type from the bytes, for the formats the Ref2VA data holds (dataset extensions are unreliable)."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "audio/wav"
    if data[:3] == b"ID3" or (len(data) > 1 and data[0] == 0xFF and data[1] & 0xE0 == 0xE0):
        return "audio/mp3"
    if data[:4] == b"fLaC":
        return "audio/flac"
    if data[:4] == b"OggS":
        return "audio/ogg"
    if data[:4] == b"\x1a\x45\xdf\xa3":
        return "video/webm"
    if data[4:8] == b"ftyp":
        return "video/quicktime" if data[8:10] == b"qt" else "video/mp4"
    raise ValueError("unrecognised Ref2VA reference bytes")


MAX_BODY_BYTES = 128 * 2**20


def _validated(arguments):
    target = arguments["target"]
    frame_count(target["duration_seconds"])
    if target["aspect_ratio"] not in RATIOS:
        raise ValueError("Unsupported Ref2VA aspect_ratio")
    prompt = str(arguments["prompt"]).strip()
    if not prompt or len(prompt) > 16000:
        raise ValueError("Ref2VA needs a nonempty prompt of at most 16000 characters")
    seed = arguments.get("seed")
    seed = 42 if seed is None else seed
    if type(seed) is not int or not 0 <= seed <= 2**63 - 1:
        raise ValueError("Ref2VA seed must be an integer from 0 through 9223372036854775807")
    return {
        "task": "ref2va",
        "prompt": prompt,
        "seed": seed,
        "target": {"aspect_ratio": target["aspect_ratio"], "duration_seconds": target["duration_seconds"]},
    }


def file_request(row, arguments):
    """The Ref2VA gateway body with each reference frozen by path and sha256.

    Saved generation state stays small; ``inline_request`` turns it into the wire body at submission.
    """
    body = _validated(arguments)
    body["conditions"] = [
        {"type": ref["kind"], "role": "reference", "file": ref["path"], "sha256": ref["sha256"]}
        for ref in ordered_references(media(row))
    ]
    return body


def inline_request(body, *, read_bytes=None):
    """Replace frozen reference files with base64 data URIs, verifying each file's sha256."""
    conditions = body.get("conditions") or []
    if not any("file" in condition for condition in conditions):
        return body
    import hashlib

    read_bytes = read_bytes or (lambda path: open(path, "rb").read())
    inlined = []
    for condition in conditions:
        if "file" not in condition:
            inlined.append(condition)
            continue
        data = read_bytes(condition["file"])
        if hashlib.sha256(data).hexdigest() != condition["sha256"]:
            raise RuntimeError(f"Frozen Ref2VA reference changed: {condition['file']}")
        uri = f"data:{sniff(data)};base64," + base64.b64encode(data).decode("ascii")
        inlined.append({"type": condition["type"], "role": condition["role"], "uri": uri})
    return {**body, "conditions": inlined}


def h3_request(row, arguments, *, read_bytes=None):
    """The Ref2VA gateway body for a validated call: every reference in worker order, as base64 data URIs."""
    return inline_request(file_request(row, arguments), read_bytes=read_bytes)
