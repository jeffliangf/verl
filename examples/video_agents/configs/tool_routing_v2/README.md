# Tool-routing prompt v2: both Sol-H3 tools, one system turn

One system turn for T2V, I2V and Ref2VA rows, so the policy chooses the tool itself. Each row's own content goes
in the user turn. The joint routing run (12-04, `../../routing.py`, `prepare-routing`) uses it.

**12-04:** both tools now say the worker fixes sampling to "four steps", not "eight steps": the gateway renders
t2va/fl2va with the SMD T2VA 4-step student and ref2va with the SMD Ref2VA 4-step student (user's change). That
sentence is the only difference from ce68e4cc; the token count of the system turn is unchanged.

## Files

- `system_prompt.txt` (1,102 characters; read it with `.strip()`, as `config.py` reads `../../system_prompt.txt`).
  - Job 1467's system prompt, unchanged (`../../system_prompt.txt`).
  - One added paragraph on attached images.
- `tools.json`: the two tools, in this order.
  - `sol_h3` (task t2va or fl2va): Job 1467's definition, identical to `../sol_h3_unified_tool.json`.
  - `sol_h3_ref2va`: Job 1585's definition (R1L), with "reference list" changed to "attachment list" in its two
    places to match the user turn's header. It is otherwise unchanged.
- `rendered_system_turn.txt`: the exact system turn Qwen3.8 sees, 10,476 characters and 2,747 tokens.
  - Rendered by verl's `apply_chat_template` with these tools and `enable_thinking: true, reasoning_effort: xhigh`.
  - It runs from `<|im_start|>system` to `<|im_end|>`.

## Order of the input

1. **System turn:** the reasoning-effort line, `# Tools` with the two definitions (one JSON line each), the call
   format and `<IMPORTANT>` reminder, and then the system prompt. Qwen's chat template fixes this order.
2. **User turn:** the attachment list, on rows with media, and then the request.
3. **Assistant turn:** opened with `<think>`. The policy writes its reasoning and then one tool call.

## User turn

T2V rows have no attachment list. I2V and Ref2VA rows share one header:

```
Attachments, in the order the generator receives them:
[Image1] = <Picture 1>: image, 1920x1080 <image>
[Video1] = <Video 1>: video, 1920x1080, 9.96 s, with sound; its soundtrack is <Audio 1> <video>
  Sound of [Video1] (you cannot hear it): <a description of its sound>
The request may also write Image 1, 图1, 图片1 or @图片1 for [Image1], and likewise for videos and audio.

<the request>
```

- A single image can carry its role at the front of its line:
  - `[Image1] = <Picture 1> (use: first frame): image, 1920x1080 <image>`
  - `[Image1] = <Picture 1> (use: reference): image, 1920x1080 <image>`
- Without a label, the system prompt's rules decide the role from the request.
- The size is the file's own. `<image>` and `<video>` are verl's placeholders for the vision tokens.
- The label comes from whatever builds the input (the gateway or the agent), not from the end user.

## Routing check

The check ran on step 275 of Job 1467, generating calls only (nothing rendered). Harness:
`~/rl-benchmarks/tool-routing-s275-20261201`.

These results are for v2 with Job 1548's Ref2VA text. The Job 1585 text in this folder has not been run yet.

| Rows | Right tool |
|---|---|
| T2V; I2V with no label or `first frame`; Ref2VA with video, audio or 2+ images | ~100% |
| I2V "Animate this image…" with `use: reference` | 98% |
| Ref2VA, one image, request asks for a first frame (e.g. "start from Image 1"), with `use: reference` | 96% |
| T2V text-only rows sent to fl2va | 3 of 1,464 sampled rows |

Still open:
- **Too short or too long for fl2va.** fl2va renders 5 to 14.375 s, so a first-frame image at 4 or 15 s needs Ref2VA.
  Only 72–81% of those rows go there.
- **Shorter prompts.** T2V and I2V prompts are about 7% and 14% shorter than with `sol_h3` alone.
