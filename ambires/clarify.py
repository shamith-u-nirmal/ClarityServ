"""Stage 4: ask a clarification question and read the user's answer."""
from typing import Optional

from .schema import Ambiguity

LETTERS = "ABCDEFGHIJ"

TEMPLATES = {
    "lexical": 'When you say "{trigger}", do you mean {options}?',
    "referential": 'Who does "{trigger}" refer to: {options}?',
    "structural": 'In "{trigger}", which do you mean: {options}?',
    "scope": "Do you mean {options}?",
    "semantic": "Do you mean {options}?",
    "pragmatic": 'By "{trigger}", do you mean {options}?',
    "quantity": 'How much should "{trigger}" order: {options}?',
}


def make_question(amb: Ambiguity) -> str:
    # Most likely reading first, so the question also shows what the system would have guessed.
    order = sorted(range(len(amb.interpretations)), key=lambda i: -amb.probs[i])
    opts = " or ".join(f"({LETTERS[k]}) {amb.interpretations[i].label}"
                       for k, i in enumerate(order))
    return TEMPLATES.get(amb.type, TEMPLATES["semantic"]).format(trigger=amb.trigger, options=opts)


def parse_answer(amb: Ambiguity, answer: str, scorer) -> Optional[str]:
    """Map the user's reply to an interpretation id, or None if still unclear."""
    order = sorted(range(len(amb.interpretations)), key=lambda i: -amb.probs[i])
    a = answer.strip().upper().strip("().")
    if a in LETTERS[: len(order)]:
        return amb.interpretations[order[LETTERS.index(a)]].id
    # Free-text reply ("the river one"): score the reply as if it were context.
    probe = Ambiguity(amb.type, amb.trigger, 0, 0, amb.interpretations)
    scorer.score("", probe, context=answer)
    return probe.interpretations[probe.best].id if probe.confidence >= 0.6 else None
