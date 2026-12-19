"""Tokenisation for product search: lowercase, alphanumeric tokens, stopwords, optional stemming."""
import re
from functools import lru_cache

import snowballstemmer

_TOKEN = re.compile(r"[a-z0-9]+")
_STEMMER = snowballstemmer.stemmer("english")

STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was were will with "
    "your you our we can".split()
)


@lru_cache(maxsize=500_000)
def _stem(tok: str) -> str:
    return _STEMMER.stemWord(tok)


def normalise(text: str) -> str:
    text = text.lower()
    # Join common split forms so "end table" / "endtable" and "night stand" / "nightstand" meet.
    text = text.replace("&", " and ").replace("-", " ").replace("’", "'").replace("'s", "")
    return text


def tokenize(text, stem: bool = True, stop: bool = True):
    if not isinstance(text, str) or not text:
        return []
    toks = _TOKEN.findall(normalise(text))
    if stop:
        toks = [t for t in toks if t not in STOPWORDS]
    if stem:
        toks = [_stem(t) for t in toks]
    return toks
