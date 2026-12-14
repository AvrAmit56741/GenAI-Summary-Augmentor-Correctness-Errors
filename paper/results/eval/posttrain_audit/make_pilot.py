"""Pilot corrections: minimal edits (old -> new) applied to the confirmed erroneous sentence, so the correct and
erroneous variants differ only at the error. Written by Claude from the source excerpt; to be checked by a native
speaker before any result is reported. family = MorphEvalHeb taxonomy family (binyan swaps -> hebrew_root_pattern_confusion)."""
import csv, json
EDITS = [
 ("47","ותתקיימו","ויתקיימו","verb_gender_swap"),
 ("55","צולמה","הצטלמה","hebrew_root_pattern_confusion"),
 ("87","באוסטרליה","על חופי אוסטרליה","directional_preposition_swap"),
 ("137","כלבה יפהפייה, מחפשת בית שיעניק לה","כלב יפהפה, מחפש בית שיעניק לו","noun_gender_swap"),
 ("197","מומלץ לאחסן","מומלץ לא לאחסן","sentence_negation"),
 ("231","שנכשלה","שנכשל","verb_gender_swap"),
 ("244","מירדן הראל","ירדן הראל","hebrew_root_pattern_confusion"),
 ("254","בקרב גברים","בקרב קבוצת הגברים","construct_state_confusion"),
 ("322","וסל סלי קש","וקליעת סלי קש","construct_state_confusion"),
 ("327","מוצר עם הזמנה מוגבלת","מהדורה מוגבלת","hebrew_root_pattern_confusion"),
 ("331","יירשם את העסקה על שמו","ירשום את העסקה על שמכם","hebrew_root_pattern_confusion"),
 ("355","משווקת","תציע","verb_tense_swap"),
 ("358","ובשנים האחרונות נבנו","ובקרוב ייבנו","verb_tense_swap"),
 ("363","מתמודד","מסתדר","hebrew_root_pattern_confusion"),
 ("370","פעולה זו זכתה","על פעולה זו זכה","verb_gender_swap"),
 ("389","שיגרה","השיגה","hebrew_root_pattern_confusion"),
 ("40","מסייעת לאחרים להתחבר","מייעצת לאחרים איך להתחבר","hebrew_root_pattern_confusion"),
 ("44","הביע תמיכה בהקדמת","הביע התנגדות לקידום","hebrew_root_pattern_confusion"),
 ("99","הצהיר","אמר","hebrew_root_pattern_confusion"),
 ("125","המסעדה של השף יותם שילה","מפעל הקוקטיילים של יותם שילה","construct_state_confusion"),
 ("164","פסטיבל כרמיאל","פסטיבל בכרמיאל","construct_state_confusion"),
 ("328","נושאי בניין גבוה","נושאי הנגר העילי","construct_state_confusion"),
 ("139","ומתרפק","ומתמסר","hebrew_root_pattern_confusion"),
]
c = {str(x["finding_id"]): x for x in json.load(open("candidates.json"))}
items = []
for fid, old, new, fam in EDITS:
    x = c[fid]; e = x["err_sentence"]
    assert e.count(old) == 1, (fid, old, e)
    items.append({**{k: x[k] for k in ("finding_id","model","error_type","article","prefix","source_claim")},
                  "family": fam, "err_sentence": e, "correct_sentence": e.replace(old, new), "edit": f"{old} -> {new}"})
json.dump(items, open("pilot_items.json","w"), ensure_ascii=False, indent=0)
with open("pilot_corrections_for_review.csv","w",newline="",encoding="utf-8-sig") as fh:
    w = csv.writer(fh); w.writerow(["finding_id","model","family","edit","erroneous_sentence","corrected_sentence","source_excerpt","ok? (native check)"])
    for i in items: w.writerow([i["finding_id"],i["model"],i["family"],i["edit"],i["err_sentence"],i["correct_sentence"],i["source_claim"][:300],""])
print(len(items), "pilot items")
