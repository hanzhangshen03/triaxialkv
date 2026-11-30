"""InternVL-family chat template (InternVL3, InternVL3.5).

Envelope and brackets are identical to Qwen3 — InternVL3.5's HF tokenizer
is a Qwen2Tokenizer extended with grounding/vision tokens, so <|im_start|>,
<|im_end|>, <think>, <tool_call>, <tool_response> all share Qwen3's IDs.

The only difference is the vision wrapper:

  * Qwen3-VL:   <|vision_start|> ... <|image_pad|>×N ... <|vision_end|>
  * InternVL:   <img>            ... <IMG_CONTEXT>×N ... </img>

We therefore subclass Qwen and just swap `vision_bracket` and `image_pad_id`.
The `<|vision_start|>` / `<|vision_end|>` / `<|image_pad|>` tokens still exist
in InternVL's vocabulary (Qwen2 inheritance) but never appear in InternVL
prompts at runtime, so we ignore them.
"""
from typing import Optional

from tagger import TokenizerProfile

from .qwen import QwenChatTemplate


class InternVLChatTemplate(QwenChatTemplate):
    """InternVL-family chat template handler."""

    name = "internvl"

    @classmethod
    def from_hf_tokenizer(cls, tokenizer) -> "InternVLChatTemplate":
        """Auto-derive from a HF tokenizer, swapping vision IDs to InternVL's."""
        profile = TokenizerProfile.from_hf_tokenizer(tokenizer)

        added = getattr(tokenizer, "added_tokens_encoder", None) or {}
        if not added:
            decoder = getattr(tokenizer, "added_tokens_decoder", None)
            if decoder:
                added = {str(t): tid for tid, t in decoder.items()}

        def _lookup(name: str) -> Optional[int]:
            return added.get(name)

        img_open = _lookup("<img>")
        img_close = _lookup("</img>")
        img_context = _lookup("<IMG_CONTEXT>")

        if img_open is not None and img_close is not None:
            profile.vision_bracket = (img_open, img_close)
        if img_context is not None:
            profile.image_pad_id = img_context

        return cls(profile)
