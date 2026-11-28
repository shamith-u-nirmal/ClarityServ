"""Run: python -m pytest -q"""
from datetime import datetime

import pytest

from inventory.agent import Agent, ApprovalRequired, Assistant
from inventory.engine import Engine

T = "2026-12-01T09:00:00"


def ev(i, typ, **p):
    return {"event_id": f"t{i}", "ts": T, "type": typ, "payload": p}


def small_engine():
    e = Engine()
    for raw in [ev(1, "stock_count", sku="CU-WIRE", qty=100),
                ev(2, "po_created", po_id="PO-1", sku="CU-WIRE", qty=50, eta="2026-12-05"),
                ev(3, "order_created", order_id="O-1", customer="Acme", crd="2026-12-20",
                   lines=[{"sku": "CU-WIRE", "qty": 120}]),
                ev(4, "order_created", order_id="O-2", customer="Acme", crd="2026-12-04",
                   lines=[{"sku": "CU-WIRE", "qty": 90}])]:
        e.ingest(raw)
    return e


def test_net_availability_formula():
    e = small_engine()
    assert e.net_availability("CU-WIRE") == 100 + 50 - (120 + 90)


def test_allocation_earliest_crd_first():
    plan, short = small_engine().plan(datetime(2026, 12, 1).date())
    assert plan["O-2"]["covered_now"]            # earlier CRD gets the on-hand stock
    assert not plan["O-1"]["covered_now"]
    assert short["CU-WIRE"] == 60                # 210 needed - 100 on hand - 50 incoming


def test_duplicates_and_malformed_change_nothing():
    e = small_engine()
    before = e.snapshot_hash()
    e.ingest(ev(1, "stock_count", sku="CU-WIRE", qty=999))          # duplicate id
    e.ingest({"event_id": "x", "ts": T, "type": "receipt", "payload": {"sku": "CU-WIRE", "qty": "abc"}})
    e.ingest("{broken json")
    assert e.snapshot_hash() == before and e.duplicates == 1 and len(e.quarantine) == 2


def test_no_po_or_email_without_human():
    e = small_engine()
    a = Agent(e)
    p = a.propose(datetime(2026, 12, 1, 10))[0]
    with pytest.raises(ApprovalRequired):
        a.send_email(p.id, "Priya", datetime(2026, 12, 1, 10))   # not approved yet
    with pytest.raises(ApprovalRequired):
        a.approve(p.id, "", datetime(2026, 12, 1, 10))            # nobody named
    event = a.approve(p.id, "Priya", datetime(2026, 12, 1, 10))
    assert event["type"] == "po_created" and not a.outbox
    with pytest.raises(ApprovalRequired):
        a.send_email(p.id, "", datetime(2026, 12, 1, 10))         # still needs a person to confirm


def test_grounding_catches_invented_numbers():
    assert Agent.grounded("net 40 kg", {"net": 40})[0]
    assert not Agent.grounded("net 45 kg", {"net": 40})[0]


def test_assistant_asks_which_order():
    e = small_engine()
    asst = Assistant(e, Agent(e))
    a = asst.ask("When will the Acme order ship?")
    assert a.action == "ASK" and "O-1" in a.question and "O-2" in a.question
    a = asst.reply(a, "O-2")
    text, facts = asst.respond(a, datetime(2026, 12, 1, 10))
    assert "O-2" in text and Agent.grounded(text, facts)[0]


# ---- planner commands: "restock the low items" (which items? how much?) ----
from datetime import datetime as _dt

from app.inventory_tab import _prefix
from inventory.agent import Agent as _Agent, Assistant as _Assistant
from inventory.engine import load_events as _load, run as _run

_NOW = _dt(2026, 12, 20, 12)


def _assistant():
    eng = _run(_prefix(_load("data/inventory/demo_stream.jsonl"), _NOW))
    return _Assistant(eng, _Agent(eng))


def test_restock_low_items_asks_which_and_how_much():
    a = _assistant()
    an = a.ask("restock the low items", "", _NOW)
    assert an.action == "ASK"
    assert {x.type for x in an.ambiguities} == {"scope", "quantity"}


def test_alert_context_answers_which_items():
    a = _assistant()
    an = a.ask("restock the low items, just the minimum",
               "Steel rod 12mm: net availability 63 kg is below safety stock 100 kg", _NOW)
    assert an.action == "RESOLVE" and set(an.chosen.values()) == {"low:net", "qty:min"}
    text, facts = a.respond(an, _NOW)
    assert _Agent.grounded(text, facts)[0]
    assert {p.sku for p in a.last_proposals} == {"PAINT-RED", "PVC-GRAN", "STEEL-ROD"}
    assert all(p.status == "PENDING" for p in a.last_proposals)      # nothing ordered without approval


def test_no_question_when_meanings_give_same_po():
    a = _assistant()
    assert a.ask("restock copper wire", "", _NOW).action != "ASK"      # both rules give 0: nothing to ask
    assert a.ask("restock 50 kg of PVC granules", "", _NOW).action != "ASK"


def test_planner_quantity_supersedes_agent_proposal():
    a = _assistant()
    auto = a.agent.propose(_NOW)
    red = next(p for p in auto if p.sku == "PAINT-RED")
    p, text, _ = a.agent.restock(_NOW, "PAINT-RED", "qty:lead")
    assert red.status == "SUPERSEDED" and p.qty > red.qty and "replaces" in text
