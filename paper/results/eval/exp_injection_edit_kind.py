"""How the pipeline realises each Hebrew-specific family: kind of edit in corrupted claims that carry one family.

For each corrupted claim labelled with exactly one family (article-level detector data, train + validation),
compare it with its original claim word by word and classify the edit. For one-word replacements, the two words
are called 'related form' when their character similarity (difflib ratio) is at least 0.5, a rough proxy for
an inflection or derivation of the same word as opposed to a different lexical item.
Output: injection_edit_kind.csv
"""
import pandas as pd, difflib, collections as C, os
ROOT = os.path.join(os.path.dirname(__file__), '..', '..', '..')
D = os.path.join(ROOT, 'thesisdatasets/finetune_datasets/2_article_level_detector_RELEASED_041225/')
MORPH = ['verb_gender_swap','noun_gender_swap','homographic_gender_errors','pronoun_reference_errors','verb_tense_swap',
         'hebrew_root_pattern_confusion','construct_state_confusion','morphological_connective_confusion',
         'directional_preposition_swap','specificity_shift_errors','idiom_collocation_corruption']
c = pd.concat([pd.read_csv(D+'train_cleaned.csv'), pd.read_csv(D+'mafat_validation.csv')]).drop_duplicates(['doc_id','original_claim','hypothesis'])
def kind(o, h):
    a, b = str(o).split(), str(h).split()
    ops = [t for t in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if t[0] != 'equal']
    dele = sum(i2-i1 for _, i1, i2, _, _ in ops); ins = sum(j2-j1 for _, _, _, j1, j2 in ops)
    if dele == ins == 1:
        _, i1, _, j1, _ = ops[0]
        r = difflib.SequenceMatcher(None, a[i1], b[j1]).ratio()
        return 'one word, related form' if r >= 0.5 else 'one word, different word'
    if ins == 0 and dele > 0: return 'deletion only'
    if dele == 0 and ins > 0: return 'insertion only'
    return 'larger rewrite'
rows = []
for f in MORPH:
    x = c[c.error_types == f]
    k = C.Counter(kind(o, h) for o, h in zip(x.original_claim, x.hypothesis)); n = sum(k.values())
    r = {'family': f, 'n': n}
    for name in ['one word, related form','one word, different word','deletion only','insertion only','larger rewrite']:
        r[name + ' %'] = round(100*k[name]/n, 1) if n else None
    rows.append(r)
out = pd.DataFrame(rows); out.to_csv(os.path.join(os.path.dirname(__file__), 'injection_edit_kind.csv'), index=False)
print(out.to_string(index=False))
