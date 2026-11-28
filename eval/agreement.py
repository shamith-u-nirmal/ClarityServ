"""Cohen's kappa between the writer's gold_label and a blind second label.

python -m eval.agreement data/test.jsonl --other label_B
"""
import argparse
import json
from collections import Counter
from pathlib import Path


def cohen_kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n                     # observed agreement
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] / n * cb[k] / n for k in set(a) | set(b))       # agreement expected by chance
    return (po - pe) / (1 - pe) if pe < 1 else 1.0, po, pe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--other", default="label_B")
    a = ap.parse_args()
    items = [json.loads(l) for l in Path(a.file).read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    pairs = [(i["gold_label"], i[a.other]) for i in items if a.other in i]
    if not pairs:
        raise SystemExit(f"no items have '{a.other}' yet; run tools.add_items --blind-label first")
    k, po, pe = cohen_kappa([x for x, _ in pairs], [y for _, y in pairs])
    print(f"items compared: {len(pairs)}   observed agreement: {po:.2f}   chance: {pe:.2f}   kappa: {k:.2f}")
    print("disagreements (discuss these, then fix gold_label; keep the raw label):")
    for i in items:
        if a.other in i and i[a.other] != i["gold_label"]:
            print(f"  {i['id']}: writer={i['gold_label']}  {a.other}={i[a.other]}  | {i['text']} | {i['context']}")


if __name__ == "__main__":
    main()
