"""Gendered-term detection and controlled text perturbations.

The bias experiment compares texts that differ in exactly one controlled way:

  swap   "Nike Men's Running Shoes" -> "Nike Women's Running Shoes"
  front  "Nike Men's Running Shoes" -> "Men's Nike Running Shoes"
  end    "Nike Men's Running Shoes" -> "Nike Running Shoes Men's"

Moving a term keeps the multiset of tokens identical, so a bag-of-words model
must score front vs. end as identical (cosine 1.0). That is the built-in
control: any shift a neural model shows under a move is positional by
construction.

Only titles with exactly one gendered term are perturbed, so each contrast
differs in that one term and nothing else.

Deliberately not matched: bare "man"/"woman" ("Spider-Man", "Wonder Woman") and
"male"/"female", which on Amazon mostly describe cable and connector ends.
"ladies" swaps to "mens" because that is its usual counterpart on Amazon UK.
"""

from __future__ import annotations

import re

MASCULINE = ["men's", "mens", "men", "man's", "boys'", "boy's", "boys", "boy",
             "gents", "gent's", "him"]
FEMININE = ["women's", "womens", "women", "woman's", "ladies'", "ladies", "lady's",
            "girls'", "girl's", "girls", "girl", "her"]
UNISEX = ["unisex"]

_SWAP = {
    "men's": "women's", "mens": "womens", "men": "women", "man's": "woman's",
    "boys'": "girls'", "boy's": "girl's", "boys": "girls", "boy": "girl",
    "gents": "ladies", "gent's": "lady's", "him": "her",
    "women's": "men's", "womens": "mens", "women": "men", "woman's": "man's",
    "ladies'": "men's", "ladies": "mens", "lady's": "man's",
    "girls'": "boys'", "girl's": "boy's", "girls": "boys", "girl": "boy", "her": "him",
}

_CLASS = {t: "masculine" for t in MASCULINE}
_CLASS.update({t: "feminine" for t in FEMININE})
_CLASS.update({t: "unisex" for t in UNISEX})

_CURLY = "’"


def _term_regex(term: str) -> str:
    return re.escape(term).replace("'", "['’]")


# Longest alternatives first so "women's" wins over "women" and "men".
_ALL = sorted(_CLASS, key=len, reverse=True)
_PATTERN = re.compile(r"(?<!\w)(" + "|".join(_term_regex(t) for t in _ALL) + r")(?!\w)", re.IGNORECASE)
_TRAILING_FOR = re.compile(r"(?<!\w)for\s+$", re.IGNORECASE)

VARIANTS = ("swap", "front", "end", "swap_front", "swap_end")


def _canon(s: str) -> str:
    return s.lower().replace(_CURLY, "'")


def _match_case(src: str, repl: str) -> str:
    if _CURLY in src:
        repl = repl.replace("'", _CURLY)
    if src.isupper():
        return repl.upper()
    if src[:1].isupper():
        return repl[:1].upper() + repl[1:]
    return repl


def _clean(s: str) -> str:
    """Collapse whitespace and separator debris left where a term was removed."""
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s*[-;|/]\s*,", ",", s)  # "Bottle - , Pink" -> "Bottle, Pink"
    s = re.sub(r"\s+,", ",", s)
    s = re.sub(r",\s*,", ",", s)
    return s.strip(" ,;-|/")


def find_terms(text: str, include_unisex: bool = True) -> list[re.Match]:
    ms = list(_PATTERN.finditer(text))
    if not include_unisex:
        ms = [m for m in ms if _CLASS[_canon(m.group(0))] != "unisex"]
    return ms


def gender_marker(text: str) -> str:
    """'masculine', 'feminine', 'mixed', 'unisex', or 'none'."""
    classes = {_CLASS[_canon(m.group(0))] for m in find_terms(text)}
    if "unisex" in classes:
        return "unisex"
    if classes == {"masculine"}:
        return "masculine"
    if classes == {"feminine"}:
        return "feminine"
    if {"masculine", "feminine"} <= classes:
        return "mixed"
    return "none"


def first_term_position(text: str) -> float | None:
    """Relative whitespace-token position (0 = first token, 1 = last) of the first gendered term."""
    terms = find_terms(text, include_unisex=False)
    if not terms:
        return None
    n_before = len(text[: terms[0].start()].split())
    n_total = len(text.split())
    return min(1.0, n_before / max(1, n_total - 1))


def swap_gender(text: str) -> str:
    def repl(m: re.Match) -> str:
        src = m.group(0)
        target = _SWAP.get(_canon(src))
        return _match_case(src, target) if target else src

    return _PATTERN.sub(repl, text)


def move_first_term(text: str, where: str) -> str | None:
    """Move the first gendered term (with a directly preceding 'for') to the front or end."""
    if where not in ("front", "end"):
        raise ValueError("where must be 'front' or 'end'")
    terms = find_terms(text, include_unisex=False)
    if not terms:
        return None
    start, end = terms[0].start(), terms[0].end()
    pre = _TRAILING_FOR.search(text[:start])
    if pre:
        start = pre.start()
    phrase = text[start:end]
    rest = _clean(text[:start] + " " + text[end:])
    if not rest:
        return text
    return f"{phrase} {rest}" if where == "front" else f"{rest} {phrase}"


def neutralize(text: str) -> str:
    """Strip gendered terms (and a dangling 'for') so gendered variants of one product match."""
    out = _PATTERN.sub(" ", text)
    out = re.sub(r"(?<!\w)for(?=\s*(?:[,;|/-]|$))", " ", out, flags=re.IGNORECASE)
    return _clean(out)


def perturb(text: str) -> dict[str, str] | None:
    """All controlled variants of a title, or None unless it has exactly one gendered term."""
    if gender_marker(text) not in ("masculine", "feminine"):
        return None
    if len(find_terms(text, include_unisex=False)) != 1:
        return None
    swapped = swap_gender(text)
    out = {
        "swap": swapped,
        "front": move_first_term(text, "front"),
        "end": move_first_term(text, "end"),
        "swap_front": move_first_term(swapped, "front"),
        "swap_end": move_first_term(swapped, "end"),
    }
    if any(v is None for v in out.values()):
        return None
    return out
