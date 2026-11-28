"""Type test (or dev) items without hand-writing JSON.

Write items:     python -m tools.add_items data/test.jsonl --annotator C
Blind-label:     python -m tools.add_items data/test.jsonl --blind-label B
List reading ids: python -m tools.add_items --ids

The writer of the TEST set must not open data/lexicon.json (cue words). Reading ids are fine.
"""
import argparse
import json
from pathlib import Path

LABELS = {"u": "UNAMBIGUOUS", "r": "RESOLVE", "a": "ASK"}
TYPES = ["lexical", "structural", "semantic", "referential", "scope", "pragmatic", "other", "none"]


def ask(prompt, allowed=None, default=None):
    while True:
        v = input(prompt).strip()
        if not v and default is not None:
            return default
        if allowed is None or v.lower() in allowed:
            return v
        print(f"  please type one of: {', '.join(sorted(allowed))}")


def load(path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8-sig").splitlines() if l.strip()]


def save(path, items):
    path.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8")


def write_items(path, annotator, prefix):
    from ambires.readings import inventory, is_valid
    items = load(path)
    print(inventory())
    print("\nEmpty sentence = stop. Each item is saved immediately.\n")
    while True:
        text = input("Sentence: ").strip()
        if not text:
            break
        context = input("Context (Enter for none): ").strip()
        label = LABELS[ask("Label  u=UNAMBIGUOUS  r=RESOLVE (context settles it)  a=ASK: ", set(LABELS))]
        if label == "UNAMBIGUOUS":
            amb_type, span = "none", ""
        else:
            amb_type = ask(f"Type {TYPES[:-1]}: ", set(TYPES[:-1]))
            span = ask("Ambiguous words, copied exactly from the sentence: ")
            while span not in text:
                span = ask("  not found in the sentence, copy it exactly: ")
        gold = ask("Intended reading id (Enter if none applies): ", default="")
        while gold and amb_type != "other" and not is_valid(gold):
            gold = ask("  unknown id; see the list above (or Enter): ", default="")
        plausible = []
        if label == "ASK":
            raw = ask("ALL plausible reading ids, comma-separated (at least 2): ")
            plausible = [p.strip() for p in raw.split(",") if p.strip()]
        item = {"id": f"{prefix}{len(items) + 1:03d}", "text": text, "context": context,
                "gold_label": label, "amb_type": amb_type, "gold_span": span,
                "gold_interpretation": gold, "plausible": plausible,
                "source": f"handwritten-{annotator}", "annotator": annotator, "notes": ""}
        items.append(item)
        save(path, items)
        print(f"  saved {item['id']}  ({len(items)} items in {path})\n")


def blind_label(path, who):
    items = load(path)
    key = f"label_{who}"
    todo = [i for i in items if key not in i]
    print(f"{len(todo)} items to label. Read the sentence and context only. q = quit (progress is saved).\n")
    for it in todo:
        print(f"[{it['id']}] {it['text']}")
        print(f"   context: {it['context'] or '(none)'}")
        v = ask("   u=UNAMBIGUOUS  r=RESOLVE  a=ASK  q=quit: ", set(LABELS) | {"q"})
        if v == "q":
            break
        it[key] = LABELS[v]
        save(path, items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?")
    ap.add_argument("--annotator", default="C")
    ap.add_argument("--prefix", default="t", help="id prefix: t for test, d for dev")
    ap.add_argument("--blind-label", metavar="NAME")
    ap.add_argument("--ids", action="store_true")
    a = ap.parse_args()
    if a.ids:
        from ambires.readings import inventory
        print(inventory())
    elif a.blind_label:
        blind_label(Path(a.file), a.blind_label)
    else:
        write_items(Path(a.file), a.annotator, a.prefix)


if __name__ == "__main__":
    main()
