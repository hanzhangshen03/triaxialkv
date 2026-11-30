"""Chat-template families for the 3-axis tagger.

Each family knows the envelope structure of its target model's chat template
(message boundaries, role encoding) plus the special-token IDs used inside
message bodies (delimiters, brackets, vision markers).

Currently supported:
  * qwen     — Qwen3, Qwen3-VL, Thinking variants
  * internvl — InternVL3, InternVL3.5 (Qwen envelope + InternVL vision tokens)
  * falcon   — Falcon3 family (multi-token role markers, multi-token brackets)
"""
from .base import ChatTemplateFamily, Message
from .qwen import QwenChatTemplate
from .internvl import InternVLChatTemplate
from .falcon import FalconChatTemplate

__all__ = [
    "ChatTemplateFamily",
    "Message",
    "QwenChatTemplate",
    "InternVLChatTemplate",
    "FalconChatTemplate",
    "auto_detect",
    "by_name",
]


_REGISTRY = {
    "qwen": QwenChatTemplate,
    "internvl": InternVLChatTemplate,
    "falcon": FalconChatTemplate,
}


def by_name(name: str, tokenizer=None) -> ChatTemplateFamily:
    """Construct a family by short name. With a tokenizer, prefer auto-derivation."""
    if name not in _REGISTRY:
        raise ValueError(
            f"Unknown chat-template family: {name!r}. "
            f"Known: {sorted(_REGISTRY)}"
        )
    cls = _REGISTRY[name]
    if tokenizer is not None and hasattr(cls, "from_hf_tokenizer"):
        try:
            return cls.from_hf_tokenizer(tokenizer)
        except Exception:
            pass
    return cls()


def auto_detect(tokenizer) -> ChatTemplateFamily:
    """Pick a family based on a HuggingFace tokenizer's added-tokens map.

    Heuristic order matters: more specific markers first.
    """
    added = getattr(tokenizer, "added_tokens_encoder", None) or {}
    if not added:
        decoder = getattr(tokenizer, "added_tokens_decoder", None)
        if decoder:
            added = {str(t): tid for tid, t in decoder.items()}

    # InternVL family: Qwen envelope + InternVL-specific vision wrapper.
    # Must precede the Qwen branch since InternVL also has <|im_start|>.
    if "<IMG_CONTEXT>" in added and "<|im_start|>" in added:
        return InternVLChatTemplate.from_hf_tokenizer(tokenizer)

    # Qwen family: <|im_start|> / <|im_end|>
    if "<|im_start|>" in added and "<|im_end|>" in added:
        return QwenChatTemplate.from_hf_tokenizer(tokenizer)

    # Falcon3 family: <|startoftext|>/<|endoftext|> in added tokens, role
    # headers are multi-token plain text (`<|system|>` → `[<, |, system, |>]`).
    if "<|startoftext|>" in added and "<|endoftext|>" in added:
        try:
            return FalconChatTemplate.from_hf_tokenizer(tokenizer)
        except Exception:
            pass

    # Default: Qwen profile (matches historical behavior).
    return QwenChatTemplate()
