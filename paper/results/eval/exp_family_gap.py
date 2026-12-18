"""Per-family synthetic-to-real gap (novelty round 3, lead 1).

For each error family: share of INJECTED unfaithful summaries that MorphEvalHeb flags, vs share of REAL
LLM summaries with a Gemini-found error of that family that it flags. Same threshold for both
(flag = P(faithful) < 0.5, as in exp_severity.py, which gives the paper's 9.1%).

Real errors: thesisdatasets/error_finder/*.csv (422 error rows -> 265 summaries). Their error names are
free-text Hebrew, so each row is mapped to one taxonomy family by GPT-5.4-mini (OpenRouter, temp 0).
Verifier scores for the 265 summaries are reused from severity.csv (no model run, no GPU).

    python exp_family_gap.py classify [n]   -> family_gap_real_labels.jsonl (resumable; n = smoke-test size)
    python exp_family_gap.py report         -> family_gap.csv, family_gap.json, printed table
"""
import glob
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp_finesure as fs  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "../../.."))
LABELS = os.path.join(HERE, "family_gap_real_labels.jsonl")
MODEL = "openai/gpt-5.4-mini"

FAMILIES = {
    "verb_gender_swap": "a verb's gender changed (הלך/הלכה), changing who acted",
    "noun_gender_swap": "a noun or adjective's gender changed (כלב/כלבה)",
    "homographic_gender_errors": "gender error via an ambiguous unvowelled form (שהם read as שה/הם)",
    "subject_verb_person_mismatch": "verb person or number does not match the subject",
    "pronoun_reference_errors": "a pronoun or possessive suffix points to the wrong person or has wrong gender/number",
    "verb_tense_swap": "tense changed (past/future/present), changing when or whether something happened",
    "hebrew_root_pattern_confusion": "a word replaced by one with a different root or nominal pattern, changing meaning",
    "verb_template_agency_reversal": "binyan change reverses who did what (חשף/נחשף, active/passive)",
    "construct_state_confusion": "construct state (smichut) broken, merged or misattached, changing possession or relation",
    "morphological_connective_confusion": "a prefixed connective or clitic changed (ש/ו/כש/מ), changing the logical relation",
    "directional_preposition_swap": "a preposition or its direction changed (מ/ל/על/ב), changing place or direction",
    "specificity_shift_errors": "general made specific or specific made general (definiteness, possessive, scope)",
    "idiom_collocation_corruption": "an idiom or fixed expression altered so its meaning changes",
    "impersonal_to_personal_verb_errors": "an impersonal or generic statement attributed to a specific actor",
    "incremental_temporal_state_mutations": "the state or stage of a process over time misreported",
    "evidentiality_source_attribution_collapse": "reported, alleged or hedged claim turned into fact, or attribution lost",
    "double_verb_dependency_errors": "wrong dependency between two verbs (who intends, who acts)",
    "sentence_negation": "negation added or removed",
    "number_swap": "a number, count or quantity changed (incl. dual vs plural)",
    "measure_unit_swap": "a unit of measure changed",
    "entity_person_swap": "a person replaced or merged with another person",
    "entity_location_swap": "a place replaced or wrongly generalized",
    "entity_organization_swap": "an organization replaced",
    "entity_date_swap": "a date or time replaced",
    "entity_title_swap": "a title, role or job replaced",
    "entity_event_swap": "an event replaced",
    "other": "none of the above (e.g. invented content, omission, not a factual error)",
}

SYSTEM = ("You classify one factual error found in a Hebrew summary into exactly one family of a fixed "
          "taxonomy. Choose the family that names the MECHANISM of the error (what changed in the words), "
          "not its consequence. Answer with JSON only: {\"family\": \"<name>\"}.\n\nFamilies:\n"
          + "\n".join(f"- {k}: {v}" for k, v in FAMILIES.items()))

FIELDS = ["correctness_error_name", "correctness_error_reasoning", "evidence_from_summary",
          "evidence_from_source_article"]


def load_rows():
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(REPO, "thesisdatasets/error_finder/*.csv")))],
                  ignore_index=True)
    d = d.dropna(subset=["generative_summary", "premise", "severity"]).reset_index(drop=True)
    d["row_id"] = range(len(d))
    return d


def user_msg(r):
    return "\n\n".join(f"{c}:\n{str(r[c])[:1500]}" for c in FIELDS)


def classify_one(key, r):
    import requests
    for attempt in range(5):
        try:
            resp = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={"model": MODEL, "temperature": 0, "max_tokens": 60, "reasoning": {"enabled": False},
                      "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_msg(r)}]},
                timeout=120)
            resp.raise_for_status()
            j = resp.json()
            txt = (j["choices"][0]["message"]["content"] or "").strip()
            fam = json.loads(txt[txt.find("{"):txt.rfind("}") + 1]).get("family", "")
            if fam not in FAMILIES:
                fam = "INVALID:" + fam
            return {"row_id": int(r["row_id"]), "family": fam, "raw": txt, "usage": j.get("usage", {})}
        except Exception as e:  # noqa: BLE001
            print(f"  retry {attempt} row {r['row_id']}: {e}", flush=True)
            time.sleep(min(2 ** attempt, 20))
    return {"row_id": int(r["row_id"]), "family": "ERROR", "raw": "", "usage": {}}


def classify(n=None):
    d = load_rows()
    done = set()
    if os.path.exists(LABELS):
        done = {json.loads(l)["row_id"] for l in open(LABELS)}
    todo = [r for _, r in d.iterrows() if r["row_id"] not in done]
    if n:
        todo = todo[:int(n)]
    print(f"{len(d)} rows, {len(done)} done, classifying {len(todo)}", flush=True)
    key = fs.get_key()
    with open(LABELS, "a") as f, ThreadPoolExecutor(8) as ex:
        for out in ex.map(lambda r: classify_one(key, r), todo):
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            f.flush()
            print(out["row_id"], out["family"], flush=True)


def wilson(k, n):
    if n == 0:
        return (float("nan"), float("nan"))
    z, p = 1.96, k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return (round(c - h, 3), round(c + h, 3))


def report():
    d = load_rows()
    lab = pd.DataFrame([json.loads(l) for l in open(LABELS)])
    d = d.merge(lab[["row_id", "family"]], on="row_id")
    print("real error rows by family:\n", d.family.value_counts().to_string())
    # pair level: reuse the verifier scores from severity.csv (same grouping keys)
    sev = pd.read_csv(os.path.join(HERE, "severity.csv"))
    fams = d.groupby(["doc_id", "premise", "generative_summary"]).family.agg(lambda x: sorted(set(x))).reset_index()
    real = sev.merge(fams, on=["doc_id", "premise", "generative_summary"], how="left")
    assert real.family.notna().all() and len(real) == 265, len(real)
    real["flag"] = real.unfaithful_prob > 0.5
    print(f"\nreal pairs {len(real)}, flagged {real.flag.mean():.3f}")

    sc = pd.read_csv(os.path.join(HERE, "scores.csv"))
    inj = sc[(sc.part == "MAFAT-Aug") & (sc.y == 0) & sc.error_types.notna()].copy()
    inj["fams"] = inj.error_types.str.split(",")
    inj["flag"] = inj.MorphEvalHeb < 0.5
    print(f"injected unfaithful {len(inj)}, flagged {inj.flag.mean():.3f}")

    rows = []
    for fam in FAMILIES:
        ri = real[real.family.apply(lambda s: fam in s)]
        ro = ri[ri.family.apply(len) == 1]
        ii = inj[inj.fams.apply(lambda s: fam in s)]
        io = ii[ii.fams.apply(len) == 1]
        rows.append({
            "family": fam,
            "injected_n": len(ii), "injected_recall": round(ii.flag.mean(), 3) if len(ii) else None,
            "injected_ci": wilson(int(ii.flag.sum()), len(ii)),
            "injected_only_n": len(io), "injected_only_recall": round(io.flag.mean(), 3) if len(io) else None,
            "real_n": len(ri), "real_flagged": int(ri.flag.sum()),
            "real_recall": round(ri.flag.mean(), 3) if len(ri) else None,
            "real_ci": wilson(int(ri.flag.sum()), len(ri)),
            "real_only_n": len(ro), "real_only_flagged": int(ro.flag.sum()),
            "real_mean_unfaithful_prob": round(ri.unfaithful_prob.mean(), 3) if len(ri) else None,
        })
    t = pd.DataFrame(rows)
    t = t[(t.injected_n > 0) | (t.real_n > 0)]
    t.to_csv(os.path.join(HERE, "family_gap.csv"), index=False)
    json.dump({"threshold": "P(faithful)<0.5", "real_pairs": len(real), "real_flagged": int(real.flag.sum()),
               "injected_unfaithful": len(inj), "injected_flagged": int(inj.flag.sum()),
               "by_family": rows, "real_family_counts": d.family.value_counts().to_dict()},
              open(os.path.join(HERE, "family_gap.json"), "w"), ensure_ascii=False, indent=1)
    pd.set_option("display.width", 250)
    print(t[["family", "injected_n", "injected_recall", "injected_only_n", "injected_only_recall",
             "real_n", "real_flagged", "real_recall", "real_ci", "real_only_n", "real_only_flagged"]].to_string(index=False))


if __name__ == "__main__":
    {"classify": classify, "report": report}[sys.argv[1]](*sys.argv[2:])
