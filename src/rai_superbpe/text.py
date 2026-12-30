# Adapted from pax-k/rai, Apache-2.0. Only normalization is retained here.
"""Romanian text normalisation and diacritic measurement.

Shared by the data pipeline and the tokenizer so both see the same text.
"""

from __future__ import annotations

import unicodedata

# Cedilla forms (legacy, wrong for Romanian) -> comma-below forms (correct).
CEDILLA_TO_COMMA = {
    "\u015f": "\u0219",  # ş -> ș
    "\u015e": "\u0218",  # Ş -> Ș
    "\u0163": "\u021b",  # ţ -> ț
    "\u0162": "\u021a",  # Ţ -> Ț
}
_CEDILLA_TABLE = str.maketrans(CEDILLA_TO_COMMA)

# Romanian diacritic letters after normalisation.
RO_DIACRITICS = frozenset("ăâîșțĂÂÎȘȚ")


_COMMA_LETTERS = frozenset("\u0219\u021b\u0218\u021a")  # ș ț Ș Ț


def _fix_stray_cedillas(text: str) -> str:
    """Turn cedillas (U+0327) that NFC would compose with a mapped ș/ț into comma-below marks (U+0326).

    Such a cedilla follows the letter within its run of combining marks, with only marks of a lower
    combining class (overlays, nukta) or other such cedillas before it; any other mark of class 202 or
    more blocks it, as in NFC.
    """
    chars = list(text)
    for i, ch in enumerate(chars):
        if ch not in _COMMA_LETTERS:
            continue
        for j in range(i + 1, len(chars)):
            c = chars[j]
            if c == "\u0327":
                chars[j] = "\u0326"
                continue
            ccc = unicodedata.combining(c)
            if ccc == 0 or ccc >= 202:
                break
    return "".join(chars)


def normalize(text: str) -> str:
    """Unicode NFC, then cedilla ş/ţ -> comma-below ș/ț.

    NFC first: a decomposed "s + U+0327" composes to "ş" and is then mapped;
    a decomposed "s + U+0326" composes straight to "ș".
    Never lowercases and never strips diacritics.

    A ş with further cedillas stacked on it ("ş" + U+0327 ...) leaves "ș" +
    U+0327 after the mapping, which is not NFC, and NFC would rebuild ş from
    it. Those cedillas become comma-below marks too, and NFC runs once more.
    The result is NFC, has no cedilla letter, and does not change when
    normalised again, here or in the tokenizer. The cost stays linear.
    """
    out = unicodedata.normalize("NFC", text).translate(_CEDILLA_TABLE)
    if "\u0327" in out:
        fixed = _fix_stray_cedillas(out)
        if fixed != out:
            out = unicodedata.normalize("NFC", fixed)
    return out
