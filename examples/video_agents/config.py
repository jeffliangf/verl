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
"""Dataset locations, prompts, and judge settings for SFT and video-agent RL."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = ROOT / "data/prompt_rewrite_aa_moviegen_eval_200.jsonl"
DEFAULT_REFERENCES = ROOT / "data/prompt_rewrite_h3_eval/outputs_self_hosted_gateway_768p"
DEFAULT_EVAL_REPO = Path.home() / "video-generation-eval"
DEFAULT_SYSTEM_PROMPT = Path(__file__).with_name("system_prompt.txt").read_text(encoding="utf-8").strip()
DEFAULT_REWRITE_INSTRUCTION = Path(__file__).with_name("rewrite_instruction.txt").read_text(encoding="utf-8").strip()
JUDGE_SETTINGS = {
    "judge_model": "gemini-4-hydrogen",
    "thinking_level": "high",
    "video_processing": "standard",
    "seed": 0,
    "max_output_tokens": None,
    "instructions_version": 4,
}
REFERENCE_FIELDS = ("h3_context_ir", "best_of_4", "best_of_16")
# Evaluation-row fields holding each reference's self-hosted H3 video path.
REFERENCE_VIDEO_FIELDS = {
    "h3_context_ir": "h3_context_ir_h3_self_hosted_video",
    "best_of_4": "best_of_4_h3_self_hosted_video",
    "best_of_16": "best_of_16_h3_self_hosted_video",
}
CANDIDATE = "video_agent"


def reference_fields(protocol):
    """New runs freeze their reference list; old runs retain the original three."""
    return tuple(protocol.get("reference_fields", REFERENCE_FIELDS))


def sample_reference_fields(protocol, sample):
    """A mixed run may freeze fewer references for one task; other runs use one list for every sample.

    A sample judged under another task's rubric (routing.judging_sample) keeps its own references (reference_task)."""
    fields = reference_fields(protocol)
    by_task = protocol.get("reference_fields_by_task")
    if not by_task:
        return fields
    return tuple(f for f in fields if f in by_task[sample.get("reference_task") or sample["task"]])


def judging_protocol(protocol, *, validate):
    """Evaluation may use Argon while training retains its original judge settings.

    With a secondary judge, training gives the primary judge its own attempt budget;
    evaluation keeps judge_max_attempts and its repair passes.
    """
    if not validate:
        secondary = protocol.get("judge_secondary")
        return {**protocol, "judge_max_attempts": secondary["primary_attempts"]} if secondary else protocol
    result = {**protocol, "judge": protocol.get("eval_judge", protocol["judge"])}
    repair = protocol.get("eval_repair", {})
    if repair.get("enabled", False):
        result["timeouts"] = {
            **protocol["timeouts"],
            "judge_request": repair["request_timeout"],
            "judge_pass": repair["pass_timeout"],
        }
    return result


def build_sft_messages(prompt: str) -> list[dict[str, str]]:
    """Build the prompt-rewrite SFT input from the original request.

    Only task instructions and the original request belong here; never teacher text.
    For SFT, append an assistant message containing the saved Context-IR target.
    """
    if not prompt.strip() or not DEFAULT_SYSTEM_PROMPT or not DEFAULT_REWRITE_INSTRUCTION:
        raise ValueError("Prompt, system prompt, and rewrite instruction must be nonempty")
    content = f"{DEFAULT_REWRITE_INSTRUCTION}\n\nUser request:\n{prompt}"
    return [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}, {"role": "user", "content": content}]
