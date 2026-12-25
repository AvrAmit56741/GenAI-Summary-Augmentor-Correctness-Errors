"""Sentence splitting and the changed sentence of a pair (used by experiments 10 and 12 and by the real-error evaluation)."""
import difflib, re
def split_sentences(text):
    """Split on sentence-final punctuation followed by white space, and on line breaks. List markers and markdown marks are removed."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", str(text).strip())
    parts = [re.sub(r"^\s*(?:[-*•#>]+|\d+[.)])\s*", "", p).replace("**", "").strip() for p in parts]
    return [p for p in parts if p]
def scored_sentences(text, min_words=4):
    """The sentences that get a score: at least min_words words (headings and list labels are left out). Never empty."""
    s = split_sentences(text); long = [x for x in s if len(x.split()) >= min_words]
    return long or s or [str(text)]
def changed_pairs(original, copy):
    """(original sentence, changed sentence) for every sentence that differs, when the two texts split into aligned sentences."""
    a, b = split_sentences(original), split_sentences(copy); out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "replace" and i2 - i1 == j2 - j1: out += [(a[i], b[j]) for i, j in zip(range(i1, i2), range(j1, j2))]
    return out
