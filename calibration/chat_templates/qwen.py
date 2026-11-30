"""Qwen-family chat template (Qwen3, Qwen3-VL, Thinking variants).

Envelope: <|im_start|>{role_token}\\n{content}<|im_end|>\\n

Roles are encoded as a single special token immediately after <|im_start|>.
Brackets used inside message bodies: <think>, <tool_call>, <tool_response>.
"""
from typing import List, Optional

from tagger import SemanticAxis, TokenizerProfile

from .base import ChatTemplateFamily, Message


class QwenChatTemplate(ChatTemplateFamily):
    """Qwen3 family chat template handler."""

    name = "qwen"

    def __init__(self, profile: Optional[TokenizerProfile] = None):
        super().__init__(profile or TokenizerProfile.qwen3())
        self._role_id_to_name = {
            tid: name for name, tid in self.profile.role_tokens.items()
        }

    @classmethod
    def from_hf_tokenizer(cls, tokenizer) -> "QwenChatTemplate":
        """Auto-derive the profile from a HuggingFace tokenizer."""
        return cls(TokenizerProfile.from_hf_tokenizer(tokenizer))

    def find_messages(self, input_ids: List[int]) -> List[Message]:
        if self.profile.im_start is None:
            return []
        n = len(input_ids)
        out: List[Message] = []
        i = 0
        while i < n:
            if input_ids[i] == self.profile.im_start:
                msg_start = i
                role_id = input_ids[i + 1] if i + 1 < n else None
                role = self._role_id_to_name.get(role_id) if role_id is not None else None
                msg_end = n - 1
                if self.profile.im_end is not None:
                    for j in range(i + 1, n):
                        if input_ids[j] == self.profile.im_end:
                            msg_end = j
                            break
                out.append(Message(msg_start, msg_end, role))
                i = msg_end + 1
            else:
                i += 1
        return out

    def infer_prefix_semantic(
        self, input_ids: List[int], end_excl: int
    ) -> SemanticAxis:
        """Heuristic for chunked-prefill window heads.

        1. Role token in the first 5 positions → use its default.
        2. Any bracket opener in the prefix → assistant content (ASSISTANT_PROSE).
        3. Default ASSISTANT_PROSE (continuation of an assistant turn is
           the most common case).
        """
        for pos in range(min(end_excl, 5)):
            tid = input_ids[pos]
            if tid in self._role_id_to_name:
                role = self._role_id_to_name[tid]
                return self.role_to_semantic(role)
        bracket_openers = {o for o, _ in self.profile.brackets.values()}
        for pos in range(end_excl):
            if input_ids[pos] in bracket_openers:
                return SemanticAxis.ASSISTANT_PROSE
        return SemanticAxis.ASSISTANT_PROSE
