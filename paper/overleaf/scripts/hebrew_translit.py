"""Transliterate Hebrew text into cjhebrew's `\\<...>` ASCII input syntax, for use in
acl_latex.tex (which uses cjhebrew, not raw Hebrew Unicode -- see the package's own comment
in the preamble). The consonant mapping below was reverse-engineered from cjhebltx.enc and
confirmed empirically by compiling test words with tectonic and checking the rendered glyphs.

IMPORTANT caveat, confirmed by controlled test (see docs/research_leads or git history for
2026-11-29 paper work): a Hebrew phrase split into MULTIPLE separate `\\<...>` calls (e.g.
because of an embedded quote mark, comma, or Latin-script number) renders with the chunks in
REVERSED relative order -- the last-typed `\\<...>` chunk ends up rightmost, not the first.
This function handles that by keeping each contiguous Hebrew run as ONE unbroken `\\<...>`
call; if you need to intentionally split a run (e.g. around a quote), either reverse the
logical chunk order when typing, or (safer) just drop/merge the interrupting character so
the run stays a single chunk, as done throughout the paper's cross-model example table.

    from translit import transliterate
    transliterate("פסטיבל בכרמיאל")  # -> "\\<psTybl bkrmy'l>"
"""
import re
import unicodedata

# consonant mapping (confirmed empirically via tectonic compile + visual check)
CONS = {
    'א': "'",  # alef
    'ב': "b",  # bet
    'ג': "g",  # gimel
    'ד': "d",  # dalet
    'ה': "h",  # he
    'ו': "w",  # vav
    'ז': "z",  # zayin
    'ח': "x",  # het
    'ט': "T",  # tet
    'י': "y",  # yod
    'כ': "k",  # kaf
    'ך': "k",  # final kaf (auto-finalizes)
    'ל': "l",  # lamed
    'מ': "m",  # mem
    'ם': "m",  # final mem
    'נ': "n",  # nun
    'ן': "n",  # final nun
    'ס': "s",  # samekh
    'ע': "`",  # ayin
    'פ': "p",  # pe
    'ף': "p",  # final pe
    'צ': "v",  # tsadi
    'ץ': "v",  # final tsadi
    'ק': "q",  # qof
    'ר': "r",  # resh
    'ש': "S",  # shin
    'ת': "t",  # tav
}
HEB_RANGE = re.compile(r'[֐-׿]')
NIQQUD = re.compile(r'[֑-ׇֽֿׁׂׅׄ]')  # vowel points/cantillation
GERESH_GERSHAYIM = {'׳': '', '״': '', '"': '', "'": ''}  # drop in-word quote marks (handled separately if needed)

def heb_run_to_cjhebrew(run: str) -> str:
    run = NIQQUD.sub('', run)
    out = []
    for ch in run:
        if ch in CONS:
            out.append(CONS[ch])
        elif ch == ' ':
            out.append(' ')
        elif ch in GERESH_GERSHAYIM:
            continue
        elif ch in '.,/-':
            out.append(ch)
        else:
            out.append('')  # drop unknown (e.g. stray punctuation)
    s = ' '.join(''.join(out).split())  # collapse whitespace
    return s

def transliterate(text: str) -> str:
    """Split into Hebrew vs non-Hebrew runs; wrap Hebrew runs in \\<...>, leave rest as literal LaTeX."""
    text = text.strip()
    pieces = []
    buf = ''
    mode = None  # 'heb' or 'other'
    for ch in text:
        is_heb = bool(HEB_RANGE.match(ch)) or (ch == ' ' and mode == 'heb')
        this_mode = 'heb' if (HEB_RANGE.match(ch) or NIQQUD.match(ch)) else ('space' if ch==' ' else 'other')
        if this_mode != mode and not (this_mode=='space'):
            if buf:
                pieces.append((mode, buf))
            buf = ch
            mode = this_mode
        else:
            buf += ch
    if buf:
        pieces.append((mode, buf))

    # merge trailing/leading spaces attached to heb runs correctly, build latex
    out = []
    for i, (m, chunk) in enumerate(pieces):
        if m == 'heb':
            translit = heb_run_to_cjhebrew(chunk)
            if translit:
                out.append('\\<' + translit + '>')
        else:
            c = chunk.strip()
            if c:
                out.append(c)
    return ' '.join(out)

if __name__ == '__main__':
    tests = [
        'פסטיבל בכרמיאל',
        'פסטיבל כרמיאל',
        '...והן התייחסו אליי בכבוד.',
        '"אות בבאר" מאת שהם סמיט',
        '"אות בבאר" של שה סמיט',
        'בשנת 1920 עלתה לארץ ישראל והתיישבה בתל אביב הקטנה',
    ]
    for t in tests:
        print(repr(t))
        print(' ->', transliterate(t))
        print()
