"""SwitchSpeak: word-level language identification for code-switched text."""

from .base import TaggedToken, Tagger
from .labels import Label

__all__ = ["Label", "TaggedToken", "Tagger", "load_tagger", "tag"]
__version__ = "0.1.0"


def load_tagger(name: str = "default", **kwargs) -> Tagger:
    """Build a tagger by name. See ``switchspeak.registry`` for the options."""
    from .registry import load_tagger as _load

    return _load(name, **kwargs)


def tag(text: str, model: str = "default") -> list[TaggedToken]:
    """Tag a sentence with a cached tagger (built once per model name)."""
    from .registry import cached_tagger

    return cached_tagger(model).tag(text)
