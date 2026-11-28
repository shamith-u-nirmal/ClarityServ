"""Run: python -m pytest -q"""
from ambires import Resolver
from ambires.detectors import detect
from eval.metrics import ece, mcnemar_exact, prf

R = Resolver(tau=0.75)


def test_no_trigger_means_proceed():
    assert R.analyze("Please close the door.").action == "PROCEED"


def test_context_resolves_lexical():
    a = R.analyze("I went to the bank.", "I needed to deposit my salary.")
    assert a.action == "RESOLVE" and a.chosen[0] == "bank.finance"


def test_no_context_asks():
    assert R.analyze("I went to the bank.").action == "ASK"


def test_clarification_updates():
    a = R.analyze("John told Bill that he was late.")
    assert a.action == "ASK"
    a = R.update(a, "Bill")          # free-text answer
    assert a.action == "RESOLVE" and a.chosen[0] == "ref:Bill"


def test_detectors_find_each_type():
    types = {x.type for s in ["I saw the man with the telescope.", "Every student read a book.",
                              "Let's meet next Friday.", "Raj and Priya are married."]
             for x in detect(s)}
    assert types == {"structural", "scope", "pragmatic", "semantic"}


def test_metrics_by_hand():
    m = prf([True, True, False, False], [True, False, True, False])
    assert m["precision"] == 0.5 and m["recall"] == 0.5
    assert abs(ece([0.9, 0.9], [True, False]) - 0.4) < 1e-9
    assert mcnemar_exact([True] * 6, [False] * 6)["p_value"] < 0.05


def test_reading_ids_and_kappa():
    from ambires.readings import is_valid
    from eval.agreement import cohen_kappa
    assert is_valid("bank.river") and is_valid("ref:Bill") and not is_valid("bank.moon")
    k, po, pe = cohen_kappa(["A", "A", "U", "U"], ["A", "A", "U", "A"])
    assert abs(po - 0.75) < 1e-9 and abs(k - 0.5) < 1e-9
