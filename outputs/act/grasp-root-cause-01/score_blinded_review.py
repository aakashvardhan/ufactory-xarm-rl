"""Unblind visual geometric-entry calls against blinded_key.json and compute agreement metrics."""
import json
from pathlib import Path

bdir = Path(__file__).resolve().parent / "blinded_review"
key = json.loads((bdir / "blinded_key.json").read_text(encoding="utf-8"))
calls = json.loads((bdir / "blinded_calls.json").read_text(encoding="utf-8"))["calls"]

rows = []
tp = fp = tn = fn = 0
for item in key:
    bid = item["blind_id"]
    pred = bool(calls[bid])
    truth = bool(item["trace_between_fingers"])
    if pred and truth:
        tp += 1
    elif pred and not truth:
        fp += 1
    elif not pred and not truth:
        tn += 1
    else:
        fn += 1
    rows.append({**item, "blinded_call": pred, "agree": pred == truth})

n = len(rows)
acc = (tp + tn) / n
pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / (n * n)
kappa = (acc - pe) / (1.0 - pe) if pe < 1.0 else 1.0

out = {
    "n_frames": n,
    "agreement_count": tp + tn,
    "accuracy": round(acc, 4),
    "cohen_kappa": round(kappa, 4),
    "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    "items": rows,
}
(bdir / "blinded_review_results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print(f"Blinded review unblinded: {tp+tn}/{n} ({100*acc:.1f}%), kappa={kappa:.3f}, TP={tp} FP={fp} TN={tn} FN={fn}")
for r in rows:
    if not r["agree"]:
        print("  DISAGREE:", r)
