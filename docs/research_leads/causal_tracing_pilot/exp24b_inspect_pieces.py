from transformers import AutoTokenizer

MODEL_ID = "Qwen/Qwen3-8B"
tok = AutoTokenizer.from_pretrained(MODEL_ID)

def show(s):
    ids = tok.encode(s, add_special_tokens=False)
    pieces = [tok.decode([i]) for i in ids]
    print(f"{s!r:>12}  ids={ids}  pieces={pieces}")

for s in ["ה", "ת", "רופא", "מנהל", "עובד", "עובדת", "דת", "עוב", "עיתונאי", "עיתונ", "אית",
          "דוקטורנטית", "דוקטורנט", "חברה", "חבר", "סמנכ\"לית", "סמנכ\"ל", "שופטת", "שופט",
          "נהגת", "נהג", "טבחית", "טבח", "זמרת", "זמר", "ציירת", "צייר"]:
    show(s)
