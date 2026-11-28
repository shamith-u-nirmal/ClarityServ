"""The closed list of reading ids that gold labels may use (shared by tools and checks)."""
import re

from .detectors import LEXICON

FIXED = {"pp:verb", "pp:noun", "scope:shared", "scope:distributive", "next:coming",
         "next:following", "recip:each_other", "recip:separately"}
LEXICAL = {s["id"]: f'{word}: {s["gloss"]}' for word, e in LEXICON.items() for s in e["senses"]}


def is_valid(rid: str) -> bool:
    """Known lexicon sense, fixed pattern id, or ref:<word> for pronoun antecedents."""
    return rid in LEXICAL or rid in FIXED or bool(re.fullmatch(r"ref:\S+", rid))


def inventory() -> str:
    lines = ["Lexical senses:"] + [f"  {k:22s} {v}" for k, v in LEXICAL.items()]
    lines += ["Structural: pp:verb (with-phrase is the tool) | pp:noun (with-phrase describes the object)",
              "Scope: scope:shared | scope:distributive",
              "Pragmatic: next:coming (this week) | next:following (next week)",
              "Semantic: recip:each_other | recip:separately",
              "Referential: ref:<Name or noun exactly as written>, e.g. ref:Bill, ref:trophy",
              "Out of coverage (system has no detector): write any id you like, e.g. other:relatives_visit"]
    return "\n".join(lines)
