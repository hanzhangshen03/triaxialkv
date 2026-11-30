"""Parity test: serving tagger (sglang) == calibration reference tagger.

The mixed-bitwidth KV design relies on the serving-side triaxial tagger
(``sglang.srt.managers.schedule_batch._build_semantic_tags``) producing tag
codes *identical* to the calibration reference (``tagger.tag_codes``): the
per-tag bitwidth map is measured against the reference and then applied by the
serving tagger at request time, so any divergence silently mis-quantizes KV.

This lives here (not inside ``serving/sglang``) because it needs both trees:
the reference lives under ``calibration/`` and the serving function lives in
``serving/sglang``.

Run:
    python -m pytest calibration/test_serving_tagger_parity.py -v
    # or, standalone:
    python calibration/test_serving_tagger_parity.py
"""
import random
import sys
from pathlib import Path

import pytest

# --- calibration reference (this directory) ---------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tagger import TokenizerProfile, tag_codes  # noqa: E402
from chat_templates import QwenChatTemplate  # noqa: E402

# --- serving tagger (serving/sglang) ----------------------------------------
_SGLANG_PY = Path(__file__).resolve().parents[1] / "serving" / "sglang" / "python"
_serving_import_error = None
try:
    sys.path.insert(0, str(_SGLANG_PY))
    from sglang.srt.managers.schedule_batch import _build_semantic_tags
except Exception as e:  # torch / sglang not installed in this env
    _serving_import_error = e
    _build_semantic_tags = None

requires_sglang = pytest.mark.skipif(
    _build_semantic_tags is None,
    reason=f"sglang not importable: {_serving_import_error}",
)

# Qwen3 special-token IDs (shared by the serving constants and the calibration
# qwen3 profile). Kept literal here so the test fails loudly if either side
# silently renumbers them.
IM_START, IM_END = 151644, 151645
THINK_S, THINK_E = 151667, 151668
TC_S, TC_E = 151657, 151658
TR_S, TR_E = 151665, 151666
VS, VE, PAD = 151652, 151653, 151655
SYS, USER, ASST, TOOL = 8948, 872, 77091, 14172
NL = 198  # "\n"

# Text-only reference: drop vision/image-pad from the profile so both sides
# agree there are no multimodal tokens (the serving call below also passes no
# per-request vision ids).
_TEXT_PROFILE = TokenizerProfile.qwen3()
_TEXT_PROFILE.vision_bracket = None
_TEXT_PROFILE.image_pad_id = None
_TEXT_FAM = QwenChatTemplate(_TEXT_PROFILE)
_MM_FAM = QwenChatTemplate()  # default profile carries the canonical vision ids


def _calib_text(ids):
    return tag_codes(ids, family=_TEXT_FAM)


def _serving_text(ids):
    return _build_semantic_tags(ids)  # no vision/pad ids -> text-only


def _calib_mm(ids):
    return tag_codes(ids, family=_MM_FAM)


def _serving_mm(ids):
    return _build_semantic_tags(
        ids, image_pad_token_id=PAD, vision_start_id=VS, vision_end_id=VE
    )


# Representative hand-written sequences, including the chunked-prefill prefix
# cases that exercise the tool-role inference (regression guard for the
# Qwen prefix tool-role bug) and a few well-formed vision groups.
_TEXT_CASES = {
    # window begins inside a tool message -> prefix default must be OBSERVATION
    "tool_prefix_unwrapped": [TOOL, NL, 8118, 9230, IM_END,
                              IM_START, ASST, NL, 7891, IM_END],
    "tool_prefix_wrapped": [TOOL, NL, TR_S, NL, 8118, 9230, NL, TR_E, IM_END,
                            IM_START, ASST, NL, 7891, IM_END],
    # tool token preceded by non-role tokens but within the first 5
    "tool_prefix_offset": [NL, NL, TOOL, NL, 8118, 9230, IM_END],
    "system_prefix": [SYS, NL, 9001, 9002, IM_START, USER, NL, 1234, IM_END],
    "assistant_prefix": [ASST, NL, 5001, 5002, IM_START, USER, NL, 1234, IM_END],
    # aligned, fully-formed multi-turn conversation
    "aligned_tool_turn": [IM_START, USER, NL, 3923, IM_END, NL,
                          IM_START, ASST, NL, TC_S, NL, 4521, NL, TC_E, IM_END, NL,
                          IM_START, TOOL, NL, TR_S, NL, 8118, NL, TR_E, IM_END, NL,
                          IM_START, ASST, NL, 7001, IM_END],
    "think_block": [IM_START, ASST, NL, THINK_S, NL, 5001, 5002, NL, THINK_E,
                    NL, 7001, IM_END],
}

_MM_CASES = {
    "vision_group_in_user": [IM_START, USER, NL, VS, PAD, PAD, PAD, VE, NL,
                             1234, IM_END],
    "vision_then_text": [IM_START, USER, NL, 3923, VS, PAD, PAD, VE, 4567,
                         IM_END],
}


@requires_sglang
@pytest.mark.parametrize("name", list(_TEXT_CASES))
def test_text_cases_parity(name):
    ids = _TEXT_CASES[name]
    assert _serving_text(ids) == _calib_text(ids), name


@requires_sglang
@pytest.mark.parametrize("name", list(_MM_CASES))
def test_multimodal_cases_parity(name):
    ids = _MM_CASES[name]
    assert _serving_mm(ids) == _calib_mm(ids), name


@requires_sglang
def test_fuzz_text_parity():
    rng = random.Random(1234)
    special = [IM_START, IM_END, THINK_S, THINK_E, TC_S, TC_E, TR_S, TR_E,
               SYS, USER, ASST, TOOL, NL]
    content = [1000, 1001, 1002, 1003]
    for _ in range(8000):
        L = rng.randint(1, 26)
        ids = [rng.choice(special) if rng.random() < 0.45 else rng.choice(content)
               for _ in range(L)]
        assert _serving_text(ids) == _calib_text(ids), ids


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
