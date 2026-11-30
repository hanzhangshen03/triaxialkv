"""Correctness tests for the 3-axis token tagger and allocation pipeline.

Covers:
  1. Per-tag synthetic inputs (every tag reachable by the tagger).
  2. Past-vs-current detection across multiple turns.
  3. Chunked-prefill prefix handling.
  4. Orphan image-pad recovery (truncated vision block).
  5. Shifted multimodal pad values (runtime serving path).
  6. End-to-end: tag -> allocation lookup -> per-token bitwidth.

Run:
    python calibration/test_tagger.py
Exits non-zero on any failure so it's usable in CI.
"""

import sys
from pathlib import Path

# Let this module run whether invoked from repo root or the calibration dir.
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "serving" / "sglang" / "python"))

from tagger import (
    MM_PAD_SHIFT_VALUE,
    ModalityAxis,
    SemanticAxis,
    Tag,
    TimeAxis,
    TokenizerProfile,
    build_triaxial_tags,
    tag_codes,
)

# Qwen3-family special-token IDs (Qwen3-32B and Qwen3-VL-32B share these).
IM_START = 151644
IM_END = 151645
THINK_START = 151667
THINK_END = 151668
TOOL_CALL_START = 151657
TOOL_CALL_END = 151658
TOOL_RESPONSE_START = 151665
TOOL_RESPONSE_END = 151666
VISION_START = 151652
VISION_END = 151653
IMAGE_PAD = 151655
ROLE_SYSTEM = 8948
ROLE_USER = 872
ROLE_ASSISTANT = 77091
ROLE_TOOL = 14172

N = 198  # newline, generic filler text token
T = 123  # arbitrary text token


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def check(condition: bool, label: str, details: str = "") -> None:
    assert condition, f"{label}   {details}"
    print(f"  PASS  {label}")


def tag_at(tags: list[Tag], pos: int) -> str:
    return tags[pos].name


def count_by_name(tags: list[Tag], name: str) -> int:
    return sum(1 for t in tags if t.name == name)


def has_tag(tags: list[Tag], time, mod, sem) -> bool:
    return any(
        t.time == time and t.modality == mod and t.semantic == sem
        for t in tags
    )


def build_msg(role: int, content: list[int]) -> list[int]:
    return [IM_START, role, N] + content + [IM_END, N]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_system_prompt_tagged_instruction():
    print("\nTest 1: system prompt -> OLDER INSTRUCTION (when followed by user msg)")
    # Need a user msg so system falls outside the current turn; build_msg wraps
    # content with im_start/role/\n ... im_end, so non-delim tokens = \n + content.
    # With one user message, the only anchor is that user start, so anything
    # before it lands in OLDER.
    ids = build_msg(ROLE_SYSTEM, [T, T, T]) + build_msg(ROLE_USER, [T])
    tags = build_triaxial_tags(ids)
    n_inst = count_by_name(tags, "OLDER|TEXT|INSTRUCTION")
    # 3 content T's + 1 leading \n in the system msg = 4
    check(n_inst == 4, "system content tokens tagged OLDER|TEXT|INSTRUCTION",
          f"expected 4, got {n_inst}; tags={[t.name for t in tags]}")


def test_user_is_current_turn():
    print("\nTest 2: user message -> CURRENT turn, USER_QUERY semantic")
    ids = build_msg(ROLE_SYSTEM, [T]) + build_msg(ROLE_USER, [T, T])
    tags = build_triaxial_tags(ids)
    n_current_query = count_by_name(tags, "CURRENT|TEXT|USER_QUERY")
    # 2 content T's + 1 leading \n in the user msg = 3
    check(n_current_query == 3, "user text tokens tagged CURRENT|TEXT|USER_QUERY",
          f"expected 3, got {n_current_query}")


def test_image_inside_vision_block():
    print("\nTest 3: images inside vision block -> IMAGE|OBSERVATION")
    vision = [VISION_START] + [IMAGE_PAD] * 10 + [VISION_END]
    ids = build_msg(ROLE_USER, vision)
    tags = build_triaxial_tags(ids)
    n_image = count_by_name(tags, "CURRENT|IMAGE|OBSERVATION")
    check(n_image == 10, "10 image_pad tokens tagged CURRENT|IMAGE|OBSERVATION",
          f"expected 10, got {n_image}; tags={[t.name for t in tags]}")


def test_shifted_pad_values_runtime():
    print("\nTest 4: sglang-shifted pad values (>= MM_PAD_SHIFT_VALUE)")
    shifted = MM_PAD_SHIFT_VALUE + 42
    vision = [VISION_START] + [shifted] * 10 + [VISION_END]
    ids = build_msg(ROLE_USER, vision)
    # Note: the shifted values do NOT match the profile's image_pad_id; they
    # are detected purely via the MM_PAD_SHIFT_VALUE threshold.
    tags = build_triaxial_tags(ids)
    n_image = count_by_name(tags, "CURRENT|IMAGE|OBSERVATION")
    check(n_image == 10, "shifted-value tokens still tagged as IMAGE",
          f"expected 10, got {n_image}")


def test_orphan_image_pad_fallback():
    print("\nTest 5: orphan image_pads outside vision block")
    # Chunked prefill cuts off <|vision_start|>; bare image_pads survive.
    # Build a sequence where image_pads appear BEFORE any im_start/vision_start.
    ids = [IMAGE_PAD] * 5 + build_msg(ROLE_USER, [T, T])
    tags = build_triaxial_tags(ids)
    # Orphan image_pads in the prefix should still be tagged IMAGE|OBSERVATION.
    # They precede the only user message, so they land in OLDER.
    n_past_image = count_by_name(tags, "OLDER|IMAGE|OBSERVATION")
    check(n_past_image == 5, "orphan image_pads -> OLDER|IMAGE|OBSERVATION",
          f"expected 5, got {n_past_image}")


def test_think_block():
    print("\nTest 6: <think> block -> REASONING")
    # Assistant message with a complete think block.
    content = [T, THINK_START] + [T, T, T] + [THINK_END, T]
    ids = build_msg(ROLE_USER, [T]) + build_msg(ROLE_ASSISTANT, content)
    tags = build_triaxial_tags(ids)
    # Thinking tokens should all be CURRENT|TEXT|REASONING.
    # User is the last user msg so assistant is also part of current turn.
    n_reason = count_by_name(tags, "CURRENT|TEXT|REASONING")
    check(n_reason == 3, "3 tokens inside <think> tagged CURRENT|TEXT|REASONING",
          f"expected 3, got {n_reason}")


def test_tool_call_block():
    print("\nTest 7: <tool_call> block -> TOOL_CALL")
    content = [T, TOOL_CALL_START] + [T, T, T, T] + [TOOL_CALL_END, T]
    ids = build_msg(ROLE_USER, [T]) + build_msg(ROLE_ASSISTANT, content)
    tags = build_triaxial_tags(ids)
    n_tc = count_by_name(tags, "CURRENT|TEXT|TOOL_CALL")
    check(n_tc == 4, "4 tokens inside <tool_call> tagged CURRENT|TEXT|TOOL_CALL",
          f"expected 4, got {n_tc}")


def test_past_vs_current_across_turns():
    print("\nTest 8: 4-bucket time split across turns")
    # Three user turns => the last 3 user starts are the anchors, so each
    # user-bounded turn maps to its own time bucket: u1/a1 -> TURN_M2,
    # u2/a2 -> TURN_M1, u3 -> CURRENT. User prose is USER_QUERY, assistant
    # prose is ASSISTANT_PROSE. Each build_msg contributes (len(content) + 1)
    # non-delim tokens (the +1 is the \n right after the role token).
    u1 = build_msg(ROLE_USER, [T] * 4)        # 5 tokens -> TURN_M2 USER_QUERY
    a1 = build_msg(ROLE_ASSISTANT, [T] * 3)   # 4 tokens -> TURN_M2 ASSISTANT_PROSE
    u2 = build_msg(ROLE_USER, [T] * 5)        # 6 tokens -> TURN_M1 USER_QUERY
    a2 = build_msg(ROLE_ASSISTANT, [T] * 3)   # 4 tokens -> TURN_M1 ASSISTANT_PROSE
    u3 = build_msg(ROLE_USER, [T] * 6)        # 7 tokens -> CURRENT USER_QUERY
    ids = u1 + a1 + u2 + a2 + u3
    tags = build_triaxial_tags(ids)
    check(count_by_name(tags, "TURN_M2|TEXT|USER_QUERY") == 5, "u1 -> TURN_M2 USER_QUERY",
          f"got {count_by_name(tags, 'TURN_M2|TEXT|USER_QUERY')}")
    check(count_by_name(tags, "TURN_M2|TEXT|ASSISTANT_PROSE") == 4, "a1 -> TURN_M2 ASSISTANT_PROSE",
          f"got {count_by_name(tags, 'TURN_M2|TEXT|ASSISTANT_PROSE')}")
    check(count_by_name(tags, "TURN_M1|TEXT|USER_QUERY") == 6, "u2 -> TURN_M1 USER_QUERY",
          f"got {count_by_name(tags, 'TURN_M1|TEXT|USER_QUERY')}")
    check(count_by_name(tags, "TURN_M1|TEXT|ASSISTANT_PROSE") == 4, "a2 -> TURN_M1 ASSISTANT_PROSE",
          f"got {count_by_name(tags, 'TURN_M1|TEXT|ASSISTANT_PROSE')}")
    check(count_by_name(tags, "CURRENT|TEXT|USER_QUERY") == 7, "u3 -> CURRENT USER_QUERY",
          f"got {count_by_name(tags, 'CURRENT|TEXT|USER_QUERY')}")


def test_chunked_prefill_prefix_with_toolcall():
    print("\nTest 9: prefix contains full <tool_call>...</tool_call>")
    # Chunked-prefill window starts mid-assistant turn: <|im_start|>assistant
    # is truncated. Content includes a complete tool_call block, then the
    # closing <|im_end|>, then a new user turn.
    prefix = [T, T, TOOL_CALL_START, T, T, T, T, T, TOOL_CALL_END, IM_END, N]
    ids = prefix + build_msg(ROLE_USER, [T, T])
    tags = build_triaxial_tags(ids)
    n_tc = count_by_name(tags, "OLDER|TEXT|TOOL_CALL")
    check(n_tc == 5, "prefix tool_call content tagged OLDER|TEXT|TOOL_CALL",
          f"expected 5, got {n_tc}")


def test_unterminated_assistant_tail():
    print("\nTest 10: unterminated assistant turn (decode in progress)")
    # No closing <|im_end|> on the assistant message. The tagger should still
    # cover the tail up to end-of-sequence.
    ids = (
        build_msg(ROLE_USER, [T] * 3)
        + [IM_START, ROLE_ASSISTANT, N, THINK_START, T, T, T]
    )
    tags = build_triaxial_tags(ids)
    n_reason = count_by_name(tags, "CURRENT|TEXT|REASONING")
    check(n_reason == 3, "unterminated <think> content tagged as REASONING",
          f"expected 3, got {n_reason}")


def test_end_to_end_allocation_lookup():
    print("\nTest 11: tag codes map correctly to bitwidths via allocation")
    # Build a representative input: system + user (with image) + think start.
    sys_content = [T] * 100
    vis = [VISION_START] + [IMAGE_PAD] * 64 + [VISION_END]
    user_content = [T] * 10 + vis + [T] * 5
    asst_content = [THINK_START, T, T]
    ids = (
        build_msg(ROLE_SYSTEM, sys_content)
        + build_msg(ROLE_USER, user_content)
        + [IM_START, ROLE_ASSISTANT, N] + asst_content
    )
    codes = tag_codes(ids)

    # Synthetic allocation map: only images at 2-bit.
    alloc = {Tag(TimeAxis.CURRENT, ModalityAxis.IMAGE, SemanticAxis.OBSERVATION).to_int(): 2}
    DEFAULT = 4
    bitwidths = [alloc.get(c, DEFAULT) for c in codes]
    n_2 = bitwidths.count(2)
    n_4 = bitwidths.count(4)
    check(n_2 == 64, f"64 image tokens -> 2-bit (got {n_2})")
    check(n_4 == len(bitwidths) - 64, "everything else -> 4-bit",
          f"expected {len(bitwidths)-64}, got {n_4}")


def test_tool_role_message_observation():
    print("\nTest 12a: tool-role message body -> OBSERVATION (BFCL)")
    # Tool role messages are the BFCL/agentic equivalent of a screenshot:
    # the body is environment feedback, not assistant prose.
    # Layout: assistant tool_call, tool response, then a fresh user msg so
    # the tool turn is in the past.
    asst = build_msg(ROLE_ASSISTANT, [TOOL_CALL_START, T, T, T, TOOL_CALL_END])
    tool_body = [TOOL_RESPONSE_START, T, T, T, T, TOOL_RESPONSE_END]
    tool_msg = build_msg(ROLE_TOOL, tool_body)
    ids = build_msg(ROLE_USER, [T]) + asst + tool_msg + build_msg(ROLE_USER, [T])
    tags = build_triaxial_tags(ids)
    # Two user messages => the tool turn sits between them, i.e. one turn back
    # from the current user message: TURN_M1.
    n_obs = count_by_name(tags, "TURN_M1|TEXT|OBSERVATION")
    # 4 content T's inside <tool_response> are OBSERVATION via the bracket.
    # The leading \n and any text outside brackets in the tool message also
    # default to OBSERVATION via the tool role's role-default semantic.
    check(n_obs >= 4, "tool-response content tagged TURN_M1|TEXT|OBSERVATION",
          f"expected >= 4, got {n_obs}; tags={[t.name for t in tags]}")


def test_tool_response_bracket():
    print("\nTest 12b: <tool_response> bracket -> OBSERVATION even outside tool role")
    # Belt-and-braces: even if a transcript wraps tool output in
    # <tool_response>...</tool_response> within a non-tool role, the bracket
    # alone should drive the OBSERVATION semantic.
    body = [T, TOOL_RESPONSE_START, T, T, T, TOOL_RESPONSE_END, T]
    ids = build_msg(ROLE_USER, [T]) + build_msg(ROLE_ASSISTANT, body)
    tags = build_triaxial_tags(ids)
    n_obs = count_by_name(tags, "CURRENT|TEXT|OBSERVATION")
    check(n_obs == 3, "3 tokens inside <tool_response> tagged OBSERVATION",
          f"expected 3, got {n_obs}")


def test_profile_qwen3_factory():
    print("\nTest 12c: TokenizerProfile.qwen3() matches hard-coded test IDs")
    p = TokenizerProfile.qwen3()
    check(p.im_start == IM_START and p.im_end == IM_END, "im_start/end match")
    check(p.brackets["tool_response"] == (TOOL_RESPONSE_START, TOOL_RESPONSE_END),
          "tool_response bracket present")
    check(p.role_tokens["tool"] == ROLE_TOOL, "tool role present")
    check(p.brackets["think"] == (THINK_START, THINK_END), "think bracket present")
    check(p.brackets["tool_call"] == (TOOL_CALL_START, TOOL_CALL_END),
          "tool_call bracket present")


def test_only_opener_no_closer():
    print("\nTest 12: <think> opens but never closes within window")
    ids = build_msg(ROLE_USER, [T]) + [IM_START, ROLE_ASSISTANT, N, THINK_START, T, T]
    tags = build_triaxial_tags(ids)
    # All 2 tokens after <think> should be REASONING.
    n_reason = count_by_name(tags, "CURRENT|TEXT|REASONING")
    check(n_reason == 2, "content after open <think> tagged REASONING",
          f"expected 2, got {n_reason}")


def main():
    print("=" * 70)
    print("3-axis tagger correctness tests")
    print("=" * 70)

    test_system_prompt_tagged_instruction()
    test_user_is_current_turn()
    test_image_inside_vision_block()
    test_shifted_pad_values_runtime()
    test_orphan_image_pad_fallback()
    test_think_block()
    test_tool_call_block()
    test_past_vs_current_across_turns()
    test_chunked_prefill_prefix_with_toolcall()
    test_unterminated_assistant_tail()
    test_end_to_end_allocation_lookup()
    test_tool_role_message_observation()
    test_tool_response_bracket()
    test_profile_qwen3_factory()
    test_only_opener_no_closer()

    print("\n" + "=" * 70)
    print("All tagger tests passed.")


if __name__ == "__main__":
    main()
