"""Base abstractions for chat-template families used by the 3-axis tagger."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Tuple

from tagger import (
    BRACKET_SEMANTIC,
    ROLE_SEMANTIC,
    SemanticAxis,
    TokenizerProfile,
)


@dataclass
class Message:
    """A single chat message span within input_ids.

    `start` and `end` are inclusive indices into input_ids.
    `role` is the normalized role string (e.g. "user", "assistant", "system",
    "tool"), or None if unrecognized — the tagger falls back to DELIMITER for
    unknown roles.
    """
    start: int
    end: int
    role: Optional[str]


class ChatTemplateFamily(ABC):
    """Per-family chat-template handling.

    Each subclass owns:
      * a `TokenizerProfile` (special token IDs for this family)
      * `find_messages` — how to scan input_ids for message envelopes
      * `infer_prefix_semantic` — what default semantic to use for the
        leading prefix (chunked-prefill window head with no envelope)

    Generic logic (delimiter detection, bracket sub-region tagging, vision
    handling, role-string → semantic mapping) lives in the base class and
    works off the profile.
    """

    name: str = "base"

    def __init__(self, profile: TokenizerProfile):
        self.profile = profile

    # ── Family-specific envelope structure ─────────────────────────────

    @abstractmethod
    def find_messages(self, input_ids: List[int]) -> List[Message]:
        """Scan input_ids and return ordered list of Message spans."""

    @abstractmethod
    def infer_prefix_semantic(
        self, input_ids: List[int], end_excl: int
    ) -> SemanticAxis:
        """Default semantic for tokens before the first message envelope.

        Used in chunked-prefill where the head of the window is the tail of
        an earlier turn and has no opener.
        """

    # ── Generic mappings (work off the profile) ────────────────────────

    def role_to_semantic(self, role: Optional[str]) -> SemanticAxis:
        """Default semantic for tokens inside a message body."""
        if role is None:
            return SemanticAxis.DELIMITER
        return ROLE_SEMANTIC.get(role, SemanticAxis.DELIMITER)

    def delimiter_ids(self) -> FrozenSet[int]:
        """Token IDs that count as DELIMITER inside a message body."""
        s = set()
        if self.profile.im_start is not None:
            s.add(self.profile.im_start)
        if self.profile.im_end is not None:
            s.add(self.profile.im_end)
        for o, c in self.profile.brackets.values():
            s.add(o)
            s.add(c)
        if self.profile.vision_bracket is not None:
            s.add(self.profile.vision_bracket[0])
            s.add(self.profile.vision_bracket[1])
        return frozenset(s)

    def role_id_set(self) -> FrozenSet[int]:
        """Token IDs that mark a role (for fall-through DELIMITER detection)."""
        return frozenset(self.profile.role_tokens.values())

    def bracket_index(self) -> Dict[int, Tuple[str, int]]:
        """opener_id → (bracket_name, closer_id)."""
        return {o: (name, c) for name, (o, c) in self.profile.brackets.items()}

    def bracket_semantic(self, name: str) -> SemanticAxis:
        """Semantic for tokens inside a named bracket region."""
        return BRACKET_SEMANTIC[name]

    def body_overrides(self, input_ids: List[int]) -> Dict[int, SemanticAxis]:
        """Per-position semantic override applied as a final pass after the
        main tagging passes. Default is empty.

        Used by families whose brackets aren't single special tokens (e.g.
        Falcon3, where <tool_call> tokenizes to 5 plain-text tokens). The
        family scans for multi-token bracket sequences and returns the
        positions whose semantic should be overridden — open/close runs to
        DELIMITER, content runs to the bracket's semantic. Time and modality
        axes are preserved; only the semantic axis changes.
        """
        return {}
