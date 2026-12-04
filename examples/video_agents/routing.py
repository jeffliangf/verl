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
"""Tool routing for rows that offer both Sol-H3 tools.

A routing row's frozen sample carries a ``routing`` block (written by data/joint_routing_v1/build.py):

- ``allowed_tools``: the tools whose calls are valid on the row. No attachment allows only ``sol_h3`` (t2va); any
  video or audio, or two or more images, only ``sol_h3_ref2va``; exactly one image allows each tool that can render the
  requested length and shape.
- ``targets``: what a call to the row's other tool must set. A one-image Ref2VA row answered by ``sol_h3`` is an fl2va
  call on ``fl2va_image`` under the fl2va contract ``targets.sol_h3.contract``. An I2V row answered by
  ``sol_h3_ref2va`` must use one of ``targets.sol_h3_ref2va``'s frame counts and named aspect ratios.
- ``judge_task_by_intent``: on one-image rows, the rubric for the intent Gemini read from the request: first frame ->
  the I2V rubric (the image is the required first frame), reference -> the Ref2VA rubric R1.1 (the image is a labelled
  reference), either -> the row's own.

``call_sample`` gives the called tool's request builder the sample in that tool's form. A call to a tool outside
``allowed_tools`` raises ``ToolNotAllowed`` before anything renders; the agent records it as an invalid call, which
video_rl.invalid_call scores. ``judging_sample`` gives the judge the sample in the form of its rubric: the intent's
rubric on one-image rows where both tools are valid, the row's own everywhere else. Evaluation keeps comparing against
the row's own reference videos (``reference_task``). Rows without a routing block keep their own tool and rubric.
"""

from copy import deepcopy

TOOLS = ("sol_h3", "sol_h3_ref2va")
OWN_TOOL = {"t2v": "sol_h3", "i2v": "sol_h3", "ref2va": "sol_h3_ref2va"}
ROUTING_VERSION = 1
WRONG_TOOL = "wrong tool"
# The one reference of an I2V row answered by sol_h3_ref2va: user tag and worker label.
FIRST_IMAGE_LABEL = {"tag": "[Image1]", "label": "<Picture 1>"}


class ToolNotAllowed(ValueError):
    """A call to a tool the row's attachments rule out, or that cannot render its requested length or shape."""


def routing(sample):
    """The sample's routing block, or None for a row without one."""
    block = sample.get("routing")
    if block is None:
        return None
    if not isinstance(block, dict) or block.get("version") != ROUTING_VERSION:
        raise ValueError(f"Unsupported routing block: {sample.get('id')}")
    allowed = block.get("allowed_tools")
    if (
        not isinstance(allowed, list)
        or not allowed
        or len(set(allowed)) != len(allowed)
        or not set(allowed) <= set(TOOLS)
    ):
        raise ValueError(f"Invalid allowed_tools: {sample.get('id')}")
    if OWN_TOOL[sample["task"]] not in allowed:
        raise ValueError(f"A row's own tool must stay valid: {sample.get('id')}")
    return block


def allowed_tools(sample):
    block = routing(sample)
    return list(block["allowed_tools"]) if block else [OWN_TOOL[sample["task"]]]


def kind(sample):
    """The routing kind (t2v, i2v, pai_multi, pai_single, edit), or the task for a row without routing."""
    block = routing(sample)
    return block["kind"] if block else sample["task"]


def call_sample(sample, tool):
    """The sample in the called tool's form; raises ToolNotAllowed for a tool the row does not allow."""
    if tool not in TOOLS:
        raise ToolNotAllowed(f"unknown tool {tool!r}")
    allowed = allowed_tools(sample)
    if tool not in allowed:
        block = routing(sample) or {}
        why = (block.get("excluded") or {}).get(tool) or block.get("rule") or f"this row takes only {allowed[0]}"
        raise ToolNotAllowed(f"{WRONG_TOOL}: {tool} is not valid for this request ({why})")
    if tool == OWN_TOOL[sample["task"]]:
        return sample
    return fl2va_view(sample) if tool == "sol_h3" else ref2va_view(sample)


def fl2va_view(sample):
    """A one-image Ref2VA row as an I2V row: its image is the first frame, under the row's fl2va contract."""
    block = routing(sample)
    if sample["task"] != "ref2va" or not block or not block.get("single_image") or "fl2va_image" not in block:
        raise ValueError(f"Only a one-image Ref2VA row has an fl2va form: {sample['id']}")
    return {
        "id": sample["id"],
        "task": "i2v",
        "source": sample["source"],
        "prompt": sample["prompt"],
        "request": sample["request"],
        "image": deepcopy(block["fl2va_image"]),
        "target": deepcopy(sample["target"]),
        "allowed_video_gen_args": deepcopy(block["targets"]["sol_h3"]["contract"]),
    }


def ref2va_view(sample, *, call=True):
    """An I2V row as a one-image Ref2VA row: its image is the only reference, labelled [Image1] = <Picture 1>.

    The user's text is the I2V request. For a call (``call``), ``allowed`` carries the lengths and named ratios a
    sol_h3_ref2va call on this row may use (``targets.sol_h3_ref2va``)."""
    block = routing(sample)
    if sample["task"] != "i2v" or not block or not isinstance(sample.get("image"), dict):
        raise ValueError(f"Only an I2V row has a one-image Ref2VA form: {sample['id']}")
    image = sample["image"]
    view = {
        "id": sample["id"],
        "task": "ref2va",
        "source": sample["source"],
        "prompt": sample["request"],
        "request": sample["request"],
        "image": None,
        "media": [{"kind": "image", "path": image["path"], "sha256": image["sha256"]}],
        "labels": [dict(FIRST_IMAGE_LABEL)],
        "edit": False,
    }
    if call:
        view["allowed"] = deepcopy(block["targets"]["sol_h3_ref2va"])
    return view


def ref2va_call_failures(view, arguments):
    """Why a parsed sol_h3_ref2va call on an I2V row (``ref2va_view``) is invalid; empty when it is valid.

    Hard rules as for Ref2VA rows: a length and named ratio the request allows, only the reference list's label, and no
    user tags left in the prompt."""
    from .ref2va_inputs import check_prompt, frame_count

    allowed = view["allowed"]
    target = arguments.get("target") or {}
    failures = []
    try:
        frames = frame_count(target.get("duration_seconds"))
    except ValueError:
        frames = None
    if frames not in allowed["allowed_num_frames"]:
        choices = ", ".join(map(str, allowed["allowed_num_frames"]))
        failures.append(f"duration resolves to {frames} frames; the request allows {choices}")
    if target.get("aspect_ratio") not in allowed["allowed_aspect_ratios"]:
        failures.append("aspect_ratio must be one of " + ", ".join(allowed["allowed_aspect_ratios"]))
    if frames is not None:
        checks = check_prompt({**view, "target": {"duration_seconds": frames / 24}}, str(arguments.get("prompt") or ""))
        if not checks["labels_in_table"]:
            failures.append("labels not in the reference list: " + ", ".join(checks["unknown_labels"]))
        if not checks["no_user_tags"]:
            failures.append("user tags left in the prompt: " + ", ".join(checks["user_tags"][:5]))
    return failures


def judge_task(sample):
    """The rubric's task: the intent's on one-image rows where both tools are valid, else the row's own."""
    block = routing(sample)
    if not block or len(block["allowed_tools"]) < 2:
        return sample.get("task")
    task = block.get("judge_task_by_intent") or sample["task"]
    if task not in ("i2v", "ref2va"):
        raise ValueError(f"Unknown judging task {task!r}: {sample['id']}")
    return task


def request_after_attachments(request):
    """A Ref2VA request without its attachment list: the instruction line and the user's text."""
    head, separator, rest = request.partition("\n\n")
    if not separator or not head.startswith(("Reference", "Attachments")) or "<image>" not in head or not rest.strip():
        raise ValueError("Unexpected Ref2VA request layout")
    return rest


def judging_sample(sample):
    """The sample as its rubric's judge expects it; evaluation still compares against the row's own references."""
    if routing(sample) is None:
        return sample
    task = judge_task(sample)
    if task == sample["task"]:
        return sample
    block = routing(sample)
    if task == "i2v":
        # A one-image Ref2VA row judged as I2V: the image is the required first frame of both videos.
        view = {
            "id": sample["id"],
            "task": "i2v",
            "source": sample["source"],
            "prompt": sample["prompt"],
            "request": request_after_attachments(sample["request"]),
            "image": deepcopy(block["fl2va_image"]),
            "target": deepcopy(sample["target"]),
        }
    else:
        # An I2V row judged by R1.1: the image is the generator's labelled reference.
        view = ref2va_view(sample, call=False)
    if "references" in sample:
        view["references"] = deepcopy(sample["references"])
    view["reference_task"] = sample["task"]
    view["judged_as"] = task
    return view
