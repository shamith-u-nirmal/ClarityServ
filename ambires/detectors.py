"""Stage 1: find POTENTIAL ambiguities and list their readings.

Each detector looks for one linguistic pattern and returns Ambiguity objects
(without probabilities). Detectors aim for high recall: it is the scorer's job
to decide whether the sentence or context already settles the meaning.
"""
import json
import re
from pathlib import Path
from typing import List

import spacy

from .schema import Ambiguity, Interpretation

NLP = spacy.load("en_core_web_sm")
LEXICON = json.loads((Path(__file__).parent.parent / "data" / "lexicon.json").read_text(encoding="utf-8"))

HUMAN_NOUNS = {"man", "woman", "boy", "girl", "teacher", "student", "doctor", "friend",
               "manager", "father", "mother", "brother", "sister", "officer", "driver"}
WEEKDAYS = {"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"}
TAGGER_SLIPS = {"PROPN", "ADJ", "ADV", "X"}
INSTRUMENT_NOUNS = {"telescope", "binoculars", "camera", "fork", "knife", "spoon", "hammer",
                    "stick", "key", "pen", "brush", "microscope", "phone"}


def lexical(doc, lexicon=None) -> List[Ambiguity]:
    lexicon = lexicon or LEXICON
    out = []
    for tok in doc:
        entry = lexicon.get(tok.lemma_.lower()) or lexicon.get(tok.text.lower())
        if not entry:
            continue
        # The small tagger often mislabels rare nouns ("python" -> ADJ/ADV), so we
        # also accept those tags for noun entries. This trades precision for recall.
        pos_ok = tok.pos_ in entry["pos"] or ("NOUN" in entry["pos"] and tok.pos_ in TAGGER_SLIPS)
        if pos_ok:
            interps = [Interpretation(s["id"], f'"{tok.text}" meaning {s["gloss"]}', s["cues"],
                                      s["prior"], label=s["gloss"]) for s in entry["senses"]]
            out.append(Ambiguity("lexical", tok.text, tok.idx, tok.idx + len(tok), interps))
    return out


def referential(doc) -> List[Ambiguity]:
    """A 3rd-person pronoun with two or more compatible antecedents before it."""
    out = []
    for tok in doc:
        if tok.pos_ != "PRON" or tok.lower_ not in {"he", "him", "she", "her", "it", "they", "them"}:
            continue
        prior_nouns = [t for t in doc[: tok.i] if t.pos_ in {"PROPN", "NOUN"} and t.dep_ != "compound"]
        if tok.lower_ in {"he", "him", "she", "her"}:
            cands = [t for t in prior_nouns if t.pos_ == "PROPN" or t.lemma_.lower() in HUMAN_NOUNS]
        elif tok.lower_ == "it":
            cands = [t for t in prior_nouns if t.pos_ == "NOUN" and "Plur" not in t.morph.get("Number")]
        else:  # they / them
            cands = [t for t in prior_nouns if "Plur" in t.morph.get("Number")]
        names = list(dict.fromkeys(c.text for c in cands))   # de-duplicate, keep order
        if len(names) >= 2:
            rewrite = lambda n: doc.text[: tok.idx] + n + doc.text[tok.idx + len(tok):]
            interps = [Interpretation(f"ref:{n}", rewrite(n), [n.lower()], 0.5, label=n)
                       for n in names[:3]]
            out.append(Ambiguity("referential", tok.text, tok.idx, tok.idx + len(tok), interps))
    return out


def pp_attachment(doc) -> List[Ambiguity]:
    """VERB + object + 'with X': is X the instrument of the verb or a feature of the object?"""
    out = []
    for tok in doc:
        if tok.lower_ != "with" or tok.dep_ != "prep":
            continue
        verb = next((a for a in tok.ancestors if a.pos_ == "VERB"), None)
        obj = next((c for c in verb.children if c.dep_ == "dobj"), None) if verb else None
        pobj = next((c for c in tok.children if c.dep_ == "pobj"), None)
        if verb is None or obj is None or pobj is None or obj.i > tok.i:
            continue
        inst_prior = 0.6 if pobj.lemma_.lower() in INSTRUMENT_NOUNS else 0.35
        span_end = pobj.idx + len(pobj)
        interps = [
            Interpretation("pp:verb", f"used the {pobj.text} to {verb.lemma_} the {obj.text}",
                           ["using", "used", "through", "looked", "my"], inst_prior),
            Interpretation("pp:noun", f"the {obj.text} who/that had the {pobj.text}",
                           ["holding", "carrying", "had", "wearing", "his", "her", "who"], 1 - inst_prior),
        ]
        out.append(Ambiguity("structural", doc.text[tok.idx:span_end], tok.idx, span_end, interps))
    return out


def scope(doc) -> List[Ambiguity]:
    """'every/each/all N ... a/an/some N' -> one shared thing, or a different one each?"""
    m = re.search(r"\b(every|each|all)\b.*?\b(a|an|some)\s+(\w+)", doc.text, flags=re.I)
    if not m:
        return []
    thing = m.group(3)
    interps = [
        Interpretation("scope:shared", f"one single {thing} shared by all",
                       ["same", "single", "one", "particular", "shared", "together", "famous"], 0.4),
        Interpretation("scope:distributive", f"possibly a different {thing} for each",
                       ["different", "own", "various", "choice", "individual", "separate", "each"], 0.6),
    ]
    return [Ambiguity("scope", m.group(0), m.start(), m.end(), interps)]


def reciprocal(doc) -> List[Ambiguity]:
    """'X and Y are/got married' -> to each other, or each to someone else?"""
    m = re.search(r"\b(\w+) and (\w+) (are|were|got|is) married\b", doc.text, flags=re.I)
    if not m or "each other" in doc.text.lower():
        return []
    interps = [
        Interpretation("recip:each_other", f"{m.group(1)} and {m.group(2)} married each other",
                       ["wedding", "couple", "together", "anniversary", "honeymoon"], 0.6),
        Interpretation("recip:separately", f"{m.group(1)} and {m.group(2)} are each married to someone else",
                       ["wife", "husband", "spouse", "respective", "separately", "kids", "colleagues"], 0.4),
    ]
    return [Ambiguity("semantic", m.group(0), m.start(), m.end(), interps)]


def temporal_deixis(doc) -> List[Ambiguity]:
    """'next Friday' -> the coming Friday, or the Friday of next week? (pragmatic)"""
    out = []
    for m in re.finditer(r"\bnext (\w+)\b", doc.text, flags=re.I):
        day = m.group(1).lower()
        if day not in WEEKDAYS:
            continue
        interps = [
            Interpretation("next:coming", f"the coming {day.title()} (this week)",
                           ["this", "week", "soon", "coming", "days", "tomorrow"], 0.5),
            Interpretation("next:following", f"{day.title()} of next week",
                           ["following", "after", "fortnight", "later"], 0.5),
        ]
        out.append(Ambiguity("pragmatic", m.group(0), m.start(), m.end(), interps))
    return out


DETECTORS = [lexical, referential, pp_attachment, scope, reciprocal, temporal_deixis]


def detect(text: str) -> List[Ambiguity]:
    doc = NLP(text)
    found = []
    for fn in DETECTORS:
        found.extend(fn(doc))
    return found
