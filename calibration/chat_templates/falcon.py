"""Falcon3-family chat template (tiiuae/Falcon3-*-Instruct).

Envelope: <|{role}|>\\n{content}\\n        (system, user)
          <|assistant|>\\n{content}<|endoftext|>\\n   (assistant)
          <|assistant|>\\n<tool_response>\\n{content}\\n</tool_response>\\n  (tool)

Unlike Qwen (single-token role markers) or Llama (single-token header_start /
header_end wrapping a multi-token role name), Falcon3's role markers are
themselves *multi-token text sequences*: ``<|system|>`` tokenizes to
``[<, |, system, |>]``. The role-name token in the middle (system / user /
assistant / tool) is a single token, but the wrapping ``<|`` / ``|>`` are not.

Tool brackets are also multi-token plain-text sequences:
    <tool_call>  → [<, tool, _, call, >]
    <tool_response> → [<, tool, _, response, >]

For these we use the per-family `body_overrides` post-pass on the tagger to
mark bracket runs DELIMITER and bracket-internal content with the appropriate
semantic, since the generic tagger only handles single-token brackets.
"""
from typing import Dict, List, Optional, Sequence, Tuple

from tagger import (
    BRACKET_SEMANTIC,
    ROLE_SEMANTIC,
    SemanticAxis,
    TokenizerProfile,
)

from .base import ChatTemplateFamily, Message


_KNOWN_ROLES = ("system", "user", "assistant", "tool")


def _find_subseq(seq: List[int], pattern: Sequence[int], start: int, end_excl: int) -> int:
    """First index >= start (and < end_excl - len(pattern) + 1) where pattern matches.
    Returns -1 if not found.
    """
    if not pattern:
        return -1
    plen = len(pattern)
    last = end_excl - plen
    p0 = pattern[0]
    pos = start
    while pos <= last:
        if seq[pos] == p0:
            ok = True
            for k in range(1, plen):
                if seq[pos + k] != pattern[k]:
                    ok = False
                    break
            if ok:
                return pos
        pos += 1
    return -1


class FalconChatTemplate(ChatTemplateFamily):
    """Falcon3 family chat template handler."""

    name = "falcon"

    def __init__(
        self,
        header_open: Tuple[int, ...],
        header_close: Tuple[int, ...],
        eos: int,
        bos: Optional[int] = None,
        role_to_token: Optional[Dict[str, int]] = None,
        bracket_seqs: Optional[Dict[str, Tuple[Tuple[int, ...], Tuple[int, ...]]]] = None,
    ):
        # The base profile uses single-token brackets / im_start / im_end. We
        # store the *first* token of header_open as im_start and first token
        # of header_close as im_end so the generic delimiter set picks them
        # up — body_overrides will tag the rest of the multi-token sequences.
        profile = TokenizerProfile(
            role_tokens=dict(role_to_token or {}),
            im_start=header_open[0],
            im_end=header_close[0],
            brackets={},  # multi-token brackets handled via body_overrides
            vision_bracket=None,
            image_pad_id=None,
        )
        super().__init__(profile)
        self.header_open = tuple(header_open)
        self.header_close = tuple(header_close)
        self.eos = eos
        self.bos = bos
        self.role_to_token = dict(role_to_token or {})
        self._token_to_role = {tid: r for r, tid in self.role_to_token.items()}
        self.bracket_seqs = dict(bracket_seqs or {})

    @classmethod
    def from_hf_tokenizer(cls, tokenizer) -> "FalconChatTemplate":
        """Auto-derive token IDs / sequences from a HuggingFace tokenizer."""
        added = getattr(tokenizer, "added_tokens_encoder", None) or {}
        if not added:
            decoder = getattr(tokenizer, "added_tokens_decoder", None)
            if decoder:
                added = {str(t): tid for tid, t in decoder.items()}

        def _enc(s: str) -> Tuple[int, ...]:
            ids = tokenizer.encode(s, add_special_tokens=False)
            return tuple(ids)

        header_open = _enc("<|")
        header_close = _enc("|>")
        if not header_open or not header_close:
            raise ValueError(
                "Tokenizer does not encode '<|' / '|>' — not a Falcon-family tokenizer."
            )

        eos_id = added.get("<|endoftext|>")
        if eos_id is None:
            eos_id = getattr(tokenizer, "eos_token_id", None)
        if eos_id is None:
            raise ValueError("Tokenizer does not expose <|endoftext|> / eos_token_id.")

        bos_id = added.get("<|startoftext|>")
        if bos_id is None:
            bos_id = getattr(tokenizer, "bos_token_id", None)

        role_to_token: Dict[str, int] = {}
        for r in _KNOWN_ROLES:
            try:
                ids = tokenizer.encode(r, add_special_tokens=False)
            except Exception:
                continue
            if len(ids) == 1:
                role_to_token[r] = ids[0]

        bracket_seqs: Dict[str, Tuple[Tuple[int, ...], Tuple[int, ...]]] = {}
        for name, (open_str, close_str) in [
            ("tool_call", ("<tool_call>", "</tool_call>")),
            ("tool_response", ("<tool_response>", "</tool_response>")),
            ("think", ("<think>", "</think>")),
        ]:
            o = _enc(open_str)
            c = _enc(close_str)
            if o and c:
                bracket_seqs[name] = (o, c)

        return cls(
            header_open=header_open,
            header_close=header_close,
            eos=eos_id,
            bos=bos_id,
            role_to_token=role_to_token,
            bracket_seqs=bracket_seqs,
        )

    def delimiter_ids(self):
        s = set(self.header_open) | set(self.header_close)
        s.add(self.eos)
        if self.bos is not None:
            s.add(self.bos)
        return frozenset(s)

    def find_messages(self, input_ids: List[int]) -> List[Message]:
        """Scan for `<| role_token |>` headers and bound the body at the next
        header (or <|endoftext|> for assistant turns).
        """
        n = len(input_ids)
        out: List[Message] = []
        ho = self.header_open
        hc = self.header_close
        ho_len = len(ho)
        hc_len = len(hc)

        # All header start positions and their roles.
        anchors: List[Tuple[int, Optional[str]]] = []
        i = 0
        while i <= n - (ho_len + 1 + hc_len):
            if all(input_ids[i + k] == ho[k] for k in range(ho_len)):
                role_id = input_ids[i + ho_len]
                # Verify trailing |> sits right after the role token.
                close_ok = (
                    i + ho_len + 1 + hc_len <= n
                    and all(input_ids[i + ho_len + 1 + k] == hc[k] for k in range(hc_len))
                )
                if close_ok and role_id in self._token_to_role:
                    anchors.append((i, self._token_to_role[role_id]))
                    i += ho_len + 1 + hc_len
                    continue
            i += 1

        if not anchors:
            return out

        for idx, (start, role) in enumerate(anchors):
            next_start = anchors[idx + 1][0] if idx + 1 < len(anchors) else n
            # Body ends one token before the next header (or at the end).
            end = next_start - 1
            # For assistant/tool turns, prefer truncating at the *first*
            # <|endoftext|> within the body to keep the trailing newline
            # outside the message (matches the chat template).
            for k in range(start, min(end, n - 1) + 1):
                if input_ids[k] == self.eos:
                    end = k
                    break
            out.append(Message(start, end, role))
        return out

    def infer_prefix_semantic(
        self, input_ids: List[int], end_excl: int
    ) -> SemanticAxis:
        """Default ASSISTANT_PROSE for chunked-prefill window heads.

        Falcon's role markers are multi-token, so we can't peek at a single
        leading token to identify the role — fall back to mid-assistant
        continuation, which is the most common case.
        """
        return SemanticAxis.ASSISTANT_PROSE

    def body_overrides(self, input_ids: List[int]) -> Dict[int, SemanticAxis]:
        """Mark multi-token tool_call / tool_response / think bracket runs.

        Returned dict: position → semantic. The tagger applies these as a
        post-pass, preserving time and modality and overriding only semantic.
        Open/close runs are tagged DELIMITER, content tokens get the
        bracket's semantic from BRACKET_SEMANTIC.
        """
        n = len(input_ids)
        if n == 0 or not self.bracket_seqs:
            return {}
        overrides: Dict[int, SemanticAxis] = {}
        # Walk all bracket types simultaneously by repeatedly finding the
        # next earliest open-sequence match across all bracket names.
        for name, (open_seq, close_seq) in self.bracket_seqs.items():
            sem = BRACKET_SEMANTIC.get(name, SemanticAxis.DELIMITER)
            ol = len(open_seq)
            cl = len(close_seq)
            pos = 0
            while pos <= n - ol:
                op = _find_subseq(input_ids, open_seq, pos, n)
                if op < 0:
                    break
                cp = _find_subseq(input_ids, close_seq, op + ol, n)
                # Mark open-run as DELIMITER.
                for k in range(op, op + ol):
                    overrides[k] = SemanticAxis.DELIMITER
                if cp < 0:
                    # No close — content extends to end of sequence.
                    for k in range(op + ol, n):
                        overrides.setdefault(k, sem)
                    break
                # Content positions get the bracket semantic.
                for k in range(op + ol, cp):
                    overrides.setdefault(k, sem)
                # Close-run: DELIMITER.
                for k in range(cp, cp + cl):
                    overrides[k] = SemanticAxis.DELIMITER
                pos = cp + cl
        return overrides
