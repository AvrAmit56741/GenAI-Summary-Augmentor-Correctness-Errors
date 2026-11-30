from transformers import AutoTokenizer

MODEL_ID = "Qwen/Qwen3-8B"
tok = AutoTokenizer.from_pretrained(MODEL_ID)

# candidate gender-marked noun/adjective pairs (fem has -ת suffix marking gender)
WORDS = [
    "העובדת", "העובד",
    "הסטודנטית", "הסטודנט",
    "הגננת", "הגנן",
    "המנהלת", "המנהל",
    "הרופאה", "הרופא",
    "השחקנית", "השחקן",
    "הכתבת", "הכתב",
    "העיתונאית", "העיתונאי",
    "המורה", "המורה",
    "התלמידה", "התלמיד",
]

for w in WORDS:
    ids = tok.encode(w, add_special_tokens=False)
    pieces = [tok.decode([i]) for i in ids]
    print(f"{w!r:>14}  ids={ids}  pieces={pieces}")
