"""Tokenization and script detection for noisy, social-media style text."""

import re
import unicodedata
from enum import Enum

# Order matters: earlier alternatives win.
_TOKEN_RE = re.compile(
    r"""
    (?P<url>https?://\S+|www\.\S+)
  | (?P<mention>@\w+)
  | (?P<hashtag>\#\w+)
  | (?P<number>\d+(?:[.,:]\d+)*(?:st|nd|rd|th|k)?)
  | (?P<word>(?:[^\W\d_]|[\u0900-\u0963\u0971-\u097F])+(?:['\u2019][^\W\d_]+)*)   # letters + Devanagari signs, inner apostrophes
  | (?P<other>\S)                            # any other single non-space char (punct, emoji)
    """,
    re.VERBOSE | re.UNICODE,
)


class Script(str, Enum):
    LATIN = "latin"
    DEVANAGARI = "devanagari"
    OTHER = "other"


def tokenize(text: str) -> list[str]:
    """Split text into tokens, keeping URLs, mentions, hashtags and emoji intact.

    Devanagari vowel signs (matras) are combining marks, which Python's \\w does not
    always match, so the word pattern adds the Devanagari block explicitly.
    That keeps "नहीं" as one token instead of splitting it into pieces.
    """
    tokens: list[str] = []
    for m in _TOKEN_RE.finditer(text):
        tok = m.group(0)
        # Devanagari vowel signs are category Mn/Mc, which [^\W\d_] does not always cover.
        # Glue any stray combining marks onto the previous token.
        if tokens and all(unicodedata.category(c).startswith("M") for c in tok):
            tokens[-1] += tok
        else:
            tokens.append(tok)
    return tokens


def _char_script(ch: str) -> Script:
    cp = ord(ch)
    if cp in (0x0964, 0x0965):  # danda / double danda are punctuation
        return Script.OTHER
    if 0x0900 <= cp <= 0x097F or 0xA8E0 <= cp <= 0xA8FF:
        return Script.DEVANAGARI
    if ch.isascii() and ch.isalpha() or unicodedata.name(ch, "").startswith("LATIN"):
        return Script.LATIN
    return Script.OTHER


def detect_script(token: str) -> Script:
    """Majority script of the alphabetic characters in a token."""
    counts = {Script.LATIN: 0, Script.DEVANAGARI: 0}
    for ch in token:
        s = _char_script(ch)
        if s in counts:
            counts[s] += 1
    if counts[Script.DEVANAGARI] == 0 and counts[Script.LATIN] == 0:
        return Script.OTHER
    return max(counts, key=counts.get)


def is_word(token: str) -> bool:
    """True if the token contains at least one letter (as opposed to punctuation/digits/emoji)."""
    return detect_script(token) is not Script.OTHER and not token.startswith(("@", "#", "http", "www."))
