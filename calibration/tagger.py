"""Universal three-axis token tagger for agentic workloads.

Each input token gets a tag = (time, modality, semantic):

  time:     OLDER | TURN_M2 | TURN_M1 | CURRENT
            — bucket by distance (in user-message-bounded turns) from the
              most recent user message. A "turn" runs from one user message
              up to (but not including) the next user message.
  modality: TEXT vs IMAGE   — language-model vs visual-encoder source
  semantic: INSTRUCTION | USER_QUERY | REASONING | TOOL_CALL | OBSERVATION
            | DELIMITER | ASSISTANT_PROSE
                            — functional role in the agent loop. USER_QUERY
              is user-prose; ASSISTANT_PROSE is assistant-prose outside any
              <think>/<tool_call> bracket.

Design split:
  * Schema (this module): closed enums + universal mappings from role-name
    and bracket-name → SemanticAxis. Hard-coded once, applies to every
    benchmark and every chat-template-based agent loop.
  * TokenizerProfile: per-model special token IDs (which integer is
    `<|im_start|>`, which is the `tool` role, etc.). Auto-derivable from
    any HF tokenizer via `TokenizerProfile.from_hf_tokenizer(tok)`.

A new agentic benchmark needs zero hand-authored config: pass its
tokenizer in, the tagger does the rest. Tags absent from a particular
workload (e.g. IMAGE in BFCL) just have zero token count and drop out
of downstream allocation naturally.

Tags encode to integers via Tag.to_int() = time*100 + modality*10 + semantic,
so they are hashable, JSON-serializable, and drop into the existing
sglang mixed-bitwidth allocation config format.
"""
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, List, NamedTuple, Optional, Tuple


# ---------------------------------------------------------------------------
# Axes — closed sets, shared across benchmarks
# ---------------------------------------------------------------------------

class TimeAxis(IntEnum):
    OLDER = 0    # 3+ user-bounded turns ago
    TURN_M2 = 1  # current turn − 2 (the second-to-last user message's turn)
    TURN_M1 = 2  # current turn − 1 (the previous user message's turn)
    CURRENT = 3  # most recent user message onward


class ModalityAxis(IntEnum):
    TEXT = 0
    IMAGE = 1


class SemanticAxis(IntEnum):
    INSTRUCTION = 0      # system prompt, tool schemas
    USER_QUERY = 1       # user-prose tokens
    REASONING = 2        # <think>...</think>
    TOOL_CALL = 3        # <tool_call>...</tool_call>
    OBSERVATION = 4      # tool responses, environment feedback (screenshots, tool output)
    DELIMITER = 5        # chat-template scaffolding
    ASSISTANT_PROSE = 6  # assistant-prose tokens outside any think/tool_call bracket


class Tag(NamedTuple):
    time: TimeAxis
    modality: ModalityAxis
    semantic: SemanticAxis

    def to_int(self) -> int:
        return int(self.time) * 100 + int(self.modality) * 10 + int(self.semantic)

    @classmethod
    def from_int(cls, code: int) -> "Tag":
        return cls(
            TimeAxis(code // 100),
            ModalityAxis((code // 10) % 10),
            SemanticAxis(code % 10),
        )

    @property
    def name(self) -> str:
        return f"{self.time.name}|{self.modality.name}|{self.semantic.name}"


def all_possible_tags() -> List[Tag]:
    return [
        Tag(t, m, s)
        for t in TimeAxis
        for m in ModalityAxis
        for s in SemanticAxis
    ]


# ---------------------------------------------------------------------------
# Universal schema mapping (model/benchmark-agnostic)
# ---------------------------------------------------------------------------

# Role name → default semantic for that message's body.
ROLE_SEMANTIC: Dict[str, SemanticAxis] = {
    "system": SemanticAxis.INSTRUCTION,
    "developer": SemanticAxis.INSTRUCTION,  # gpt-oss
    "user": SemanticAxis.USER_QUERY,
    "assistant": SemanticAxis.ASSISTANT_PROSE,
    "tool": SemanticAxis.OBSERVATION,
    "ipython": SemanticAxis.OBSERVATION,    # Llama tool-response role
}

# Bracket name → semantic for tokens inside that bracket region.
# "vision" is special-cased (modality override on image-pad ids only).
BRACKET_SEMANTIC: Dict[str, SemanticAxis] = {
    "think": SemanticAxis.REASONING,
    "tool_call": SemanticAxis.TOOL_CALL,
    "tool_response": SemanticAxis.OBSERVATION,
    "header": SemanticAxis.DELIMITER,        # Llama role-name region
}


# ---------------------------------------------------------------------------
# TokenizerProfile — per-model integer IDs
# ---------------------------------------------------------------------------

# sglang shifts multimodal pad token values to avoid overlap with valid text
# IDs. See schedule_batch.MM_PAD_SHIFT_VALUE. Treat any token >= this
# threshold as an image pad regardless of the configured ID.
MM_PAD_SHIFT_VALUE = 1_000_000


@dataclass
class TokenizerProfile:
    """Vocabulary IDs for the special tokens this tagger cares about.

    Build via `TokenizerProfile.from_hf_tokenizer(tok)` for any HF tokenizer,
    or use `TokenizerProfile.qwen3()` for the Qwen3 family default.

    Missing entries (e.g. text-only model has no image_pad_id) are fine —
    the tagger just won't emit those tags.
    """
    role_tokens: Dict[str, int] = field(default_factory=dict)
    im_start: Optional[int] = None
    im_end: Optional[int] = None
    brackets: Dict[str, Tuple[int, int]] = field(default_factory=dict)  # name → (open, close)
    vision_bracket: Optional[Tuple[int, int]] = None
    image_pad_id: Optional[int] = None

    @classmethod
    def qwen3(cls) -> "TokenizerProfile":
        """Default profile for the Qwen3 family (Qwen3, Qwen3-VL, Thinking variants)."""
        return cls(
            role_tokens={
                "system": 8948,
                "user": 872,
                "assistant": 77091,
                "tool": 14172,
            },
            im_start=151644,
            im_end=151645,
            brackets={
                "think": (151667, 151668),
                "tool_call": (151657, 151658),
                "tool_response": (151665, 151666),
            },
            vision_bracket=(151652, 151653),
            image_pad_id=151655,
        )

    @classmethod
    def from_hf_tokenizer(cls, tokenizer) -> "TokenizerProfile":
        """Auto-derive from a HuggingFace tokenizer.

        - Bracket / vision / image_pad tokens come from the added-tokens map
          via name match (`<|im_start|>`, `<think>`, `<tool_call>`, ...).
        - Role tokens are derived by encoding the role name and taking the
          single-token result. Tokenizers that split a role name across
          multiple tokens have that role omitted, and its messages will be
          tagged with the parent message's default — usually safe.
        """
        added = getattr(tokenizer, "added_tokens_encoder", None) or {}
        if not added:
            decoder = getattr(tokenizer, "added_tokens_decoder", None)
            if decoder:
                added = {str(t): tid for tid, t in decoder.items()}

        def _lookup(*candidates: str) -> Optional[int]:
            for c in candidates:
                if c in added:
                    return added[c]
            return None

        roles: Dict[str, int] = {}
        for r in ROLE_SEMANTIC:
            try:
                ids = tokenizer.encode(r, add_special_tokens=False)
            except Exception:
                continue
            if len(ids) == 1:
                roles[r] = ids[0]

        brackets: Dict[str, Tuple[int, int]] = {}
        for name, (open_str, close_str) in [
            ("think", ("<think>", "</think>")),
            ("tool_call", ("<tool_call>", "</tool_call>")),
            ("tool_response", ("<tool_response>", "</tool_response>")),
        ]:
            o, c = _lookup(open_str), _lookup(close_str)
            if o is not None and c is not None:
                brackets[name] = (o, c)

        vstart = _lookup("<|vision_start|>")
        vend = _lookup("<|vision_end|>")
        vision_bracket = (vstart, vend) if (vstart is not None and vend is not None) else None

        return cls(
            role_tokens=roles,
            im_start=_lookup("<|im_start|>"),
            im_end=_lookup("<|im_end|>"),
            brackets=brackets,
            vision_bracket=vision_bracket,
            image_pad_id=_lookup("<|image_pad|>"),
        )


# ---------------------------------------------------------------------------
# Tagger
# ---------------------------------------------------------------------------

def _is_image_pad(tid: int, image_pad_id: Optional[int]) -> bool:
    if tid >= MM_PAD_SHIFT_VALUE:
        return True
    return image_pad_id is not None and tid == image_pad_id


def _tag_range(
    input_ids: List[int],
    start: int,
    end: int,
    default_sem: SemanticAxis,
    tags: List[Optional[Tag]],
    time_fn,
    profile: TokenizerProfile,
    delim_set: frozenset,
    role_id_set: frozenset,
    bracket_idx: Dict[int, Tuple[str, int]],
) -> None:
    """Tag positions [start, end] inclusive. Sub-region detection inside."""
    vstart = profile.vision_bracket[0] if profile.vision_bracket else None
    vend = profile.vision_bracket[1] if profile.vision_bracket else None
    image_pad_id = profile.image_pad_id

    pos = start
    while pos <= end:
        tid = input_ids[pos]
        t = time_fn(pos)

        # Vision bracket — special-cased to flip modality on image-pad ids.
        if vstart is not None and tid == vstart:
            tags[pos] = Tag(t, ModalityAxis.TEXT, SemanticAxis.DELIMITER)
            pos += 1
            while pos <= end and input_ids[pos] != vend:
                tt = time_fn(pos)
                if _is_image_pad(input_ids[pos], image_pad_id):
                    tags[pos] = Tag(tt, ModalityAxis.IMAGE, SemanticAxis.OBSERVATION)
                else:
                    tags[pos] = Tag(tt, ModalityAxis.TEXT, SemanticAxis.DELIMITER)
                pos += 1
            if pos <= end:
                tags[pos] = Tag(time_fn(pos), ModalityAxis.TEXT, SemanticAxis.DELIMITER)
                pos += 1
            continue

        # Generic bracket — semantic determined by bracket name via universal map.
        if tid in bracket_idx:
            name, close_id = bracket_idx[tid]
            sem = BRACKET_SEMANTIC[name]
            tags[pos] = Tag(t, ModalityAxis.TEXT, SemanticAxis.DELIMITER)
            pos += 1
            while pos <= end and input_ids[pos] != close_id:
                tt = time_fn(pos)
                if input_ids[pos] in delim_set:
                    tags[pos] = Tag(tt, ModalityAxis.TEXT, SemanticAxis.DELIMITER)
                else:
                    tags[pos] = Tag(tt, ModalityAxis.TEXT, sem)
                pos += 1
            if pos <= end:
                tags[pos] = Tag(time_fn(pos), ModalityAxis.TEXT, SemanticAxis.DELIMITER)
                pos += 1
            continue

        # Generic delimiter / role marker.
        if tid in delim_set or tid in role_id_set:
            tags[pos] = Tag(t, ModalityAxis.TEXT, SemanticAxis.DELIMITER)
            pos += 1
            continue

        # Orphan image_pad (truncated chunked-prefill window).
        if _is_image_pad(tid, image_pad_id):
            tags[pos] = Tag(t, ModalityAxis.IMAGE, SemanticAxis.OBSERVATION)
            pos += 1
            continue

        tags[pos] = Tag(t, ModalityAxis.TEXT, default_sem)
        pos += 1


def build_triaxial_tags(
    input_ids: List[int],
    profile: Optional[TokenizerProfile] = None,
    family: Optional["ChatTemplateFamily"] = None,
) -> List[Tag]:
    """Tag every token of a sequence with (time, modality, semantic).

    `family` (preferred) selects the chat-template family: Qwen, Llama, etc.
    If unset, falls back to a Qwen family built from `profile` (or the default
    Qwen3 profile, which carries the canonical vision/image_pad IDs).

    Algorithm:
      1. Family scans for message spans (Qwen: <|im_start|>...<|im_end|>;
         Llama: <|start_header_id|>...<|eot_id|>).
      2. Current turn = from the last user-role message onward.
      3. Tag each message body with sub-region detection (vision, brackets).
         A leading prefix (tokens before the first envelope opener) gets the
         family-inferred default semantic.
    """
    from chat_templates import QwenChatTemplate

    if family is None:
        family = QwenChatTemplate(profile or TokenizerProfile.qwen3())
    profile = family.profile
    n = len(input_ids)
    tags: List[Optional[Tag]] = [None] * n

    delim_set = family.delimiter_ids()
    role_id_set = family.role_id_set()
    bracket_idx = family.bracket_index()

    # Pass 1: family-specific message detection.
    messages = family.find_messages(input_ids)

    # Bucket each position by distance (in user-message-bounded turns) from
    # the most recent user message. Anchors are the last 3 user-message
    # starts in order; positions at-or-after each anchor map to TURN_M2,
    # TURN_M1, CURRENT respectively.
    user_starts = [m.start for m in messages if m.role == "user"]
    if user_starts:
        anchors = user_starts[-3:]
    elif messages:
        # Pure-assistant captures (no user messages): preserve old behavior
        # of treating the last message as the current turn.
        anchors = [messages[-1].start]
    else:
        anchors = []

    def _time(pos: int) -> TimeAxis:
        if not anchors:
            return TimeAxis.OLDER
        if pos >= anchors[-1]:
            return TimeAxis.CURRENT
        if len(anchors) >= 2 and pos >= anchors[-2]:
            return TimeAxis.TURN_M1
        if len(anchors) >= 3 and pos >= anchors[-3]:
            return TimeAxis.TURN_M2
        return TimeAxis.OLDER

    # Pass 2: tag leading prefix (chunked-prefill window head).
    first_msg_start = messages[0].start if messages else n
    if first_msg_start > 0:
        prefix_default_sem = family.infer_prefix_semantic(input_ids, first_msg_start)
        _tag_range(
            input_ids, 0, first_msg_start - 1, prefix_default_sem, tags,
            _time, profile, delim_set, role_id_set, bracket_idx,
        )

    # Pass 3: tag each message body.
    for msg in messages:
        default_sem = family.role_to_semantic(msg.role)
        _tag_range(
            input_ids, msg.start, msg.end, default_sem, tags,
            _time, profile, delim_set, role_id_set, bracket_idx,
        )

    # Fill any remaining (shouldn't normally happen).
    for i in range(n):
        if tags[i] is None:
            tags[i] = Tag(TimeAxis.OLDER, ModalityAxis.TEXT, SemanticAxis.DELIMITER)

    # Pass 4: family-specific multi-token bracket overrides (Falcon-style).
    # Default body_overrides is empty for Qwen/Llama; non-empty for families
    # whose brackets aren't single special tokens.
    overrides = family.body_overrides(input_ids)
    if overrides:
        for pos, new_sem in overrides.items():
            if 0 <= pos < n:
                t = tags[pos]
                tags[pos] = Tag(t.time, t.modality, new_sem)

    return tags  # type: ignore[return-value]


def tag_codes(
    input_ids: List[int],
    profile: Optional[TokenizerProfile] = None,
    family: Optional["ChatTemplateFamily"] = None,
) -> List[int]:
    """Shortcut: return integer codes instead of Tag tuples."""
    return [t.to_int() for t in build_triaxial_tags(
        input_ids, profile=profile, family=family,
    )]
