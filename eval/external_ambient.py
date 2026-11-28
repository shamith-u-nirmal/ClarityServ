"""Independent detection test on AmbiEnt (Liu et al., EMNLP 2023; CC BY 4.0).

Linguists labelled every premise/hypothesis sentence as ambiguous or not. Nobody on our team
wrote these sentences, so this is a fair (if hard) check of DETECTION. It cannot test resolution:
AmbiEnt's readings don't use our reading ids.

Get the data once:   git clone --depth 1 https://github.com/alisawuffles/ambient.git
Run:                 python -m eval.external_ambient ambient/AmbiEnt/test.jsonl
                     (add --categories ambient/AmbiEnt/analysis/category_annotations.jsonl)
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from ambires import Resolver
from ambires.detectors import detect
from ambires.scorer import CueScorer
from eval.metrics import prf


def load_sentences(path):
    lab = defaultdict(list)
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            lab[r["premise"].strip()].append(bool(r["premise_ambiguous"]))
            lab[r["hypothesis"].strip()].append(bool(r["hypothesis_ambiguous"]))
    return [(s, any(v)) for s, v in lab.items()]      # 3 sentences with conflicting labels -> ambiguous


def ci(gold, pred, n=1000, seed=0):
    rng, idx, vals = random.Random(seed), list(range(len(gold))), []
    for _ in range(n):
        s = [rng.choice(idx) for _ in idx]
        vals.append(prf([gold[i] for i in s], [pred[i] for i in s])["f1"])
    vals.sort()
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--categories")
    ap.add_argument("--tau", type=float, default=0.65)
    ap.add_argument("--beta", type=float, default=2.0)
    a = ap.parse_args()
    data = load_sentences(a.file)
    gold = [g for _, g in data]
    resolver = Resolver(CueScorer(a.beta), tau=a.tau)
    triggers = {s: detect(s) for s, _ in data}
    rng = random.Random(1)
    rate = sum(gold) / len(gold)
    systems = {
        "Flag everything": [True] * len(data),
        f"Random at base rate ({rate:.0%})": [rng.random() < rate for _ in data],
        "Any trigger fires (B2-style)": [bool(triggers[s]) for s, _ in data],
        f"PROPOSED (tau={a.tau})": [resolver.ambiguous_in_isolation(s) for s, _ in data],
    }
    print(f"{len(data)} unique sentences, {sum(gold)} ambiguous ({rate:.1%}), "
          f"{len(data) - sum(gold)} unambiguous\n")
    print(f"{'system':34s} {'precision':>9s} {'recall':>7s} {'F1':>6s}  F1 95% CI     false-alarm rate")
    for name, pred in systems.items():
        m = prf(gold, pred)
        lo, hi = ci(gold, pred)
        neg = [p for p, g in zip(pred, gold) if not g]
        print(f"{name:34s} {m['precision']:9.3f} {m['recall']:7.3f} {m['f1']:6.3f}  [{lo:.3f}, {hi:.3f}]"
              f"   {sum(neg) / len(neg):.3f}")
    prop = systems[f"PROPOSED (tau={a.tau})"]
    hits = [(s, g) for (s, g), p in zip(data, prop) if p]
    print(f"\nExamples the system flagged ({len(hits)}):")
    for s, g in hits[:12]:
        print(f"  [{'ambiguous' if g else 'NOT ambiguous'}] {s}")

    if a.categories:   # recall by ambiguity type on the 100 type-annotated examples
        pred = dict(zip([s for s, _ in data], prop))
        by = defaultdict(lambda: [0, 0])
        for line in Path(a.categories).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            s = (r["premise"] if r["premise_ambiguous"] else r["hypothesis"]).strip()
            if s in pred:
                by[r["category"]][0] += pred[s]
                by[r["category"]][1] += 1
        print("\nRecall by ambiguity type (100 annotated examples that appear in this split):")
        for cat, (h, n) in sorted(by.items(), key=lambda kv: -kv[1][1]):
            print(f"  {cat:22s} {h}/{n}")


if __name__ == "__main__":
    main()
