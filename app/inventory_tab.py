"""Streamlit tab for the Smart Inventory Intelligence bonus problem."""
import json
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

from ambires.clarify import LETTERS
from inventory.agent import Agent, ApprovalRequired, Assistant
from inventory.engine import MATERIALS, PROCESSING_DAYS, RISK_BUFFER_DAYS, run

ROOT = Path(__file__).resolve().parent.parent
START = datetime(2026, 12, 1)
RISK_ICON = {"LATE": "🔴 LATE", "AT_RISK": "🟠 AT RISK", "OK": "🟢 OK"}
KIND_ICON = {"STOCKOUT_RISK": "🔴", "ORDER_RISK": "🟠", "SUPPLIER_DELAY": "🚚", "DEMAND_SPIKE": "📈",
             "DISCREPANCY": "⚖️", "FEED_GAP": "📡", "FEED_MALFORMED": "🧩", "LOW_STOCK": "🟡"}


def _parse(lines):
    out = []
    for line in lines:
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                out.append(line)
    return out


def _prefix(events, cutoff):
    """Events in arrival order up to the first valid event at or after the cutoff."""
    out = []
    for e in events:
        if isinstance(e, dict):
            try:
                if datetime.fromisoformat(str(e.get("ts"))) >= cutoff:
                    break
            except ValueError:
                pass
        out.append(e)
    return out


def render():
    ss = st.session_state
    ss.setdefault("inv_approved", [])     # po_created events produced by human approval
    ss.setdefault("inv_emails", {})       # pid -> draft email (after approval)
    ss.setdefault("inv_outbox", [])       # simulated sent emails
    ss.setdefault("inv_rejected", set())  # materials whose proposal a person rejected

    st.markdown("Replays a live stream of inventory and order events, computes **net availability = on hand + "
                "incoming − allocated**, allocates stock by a documented rule, projects each order's ship date "
                "against its **CRD**, raises early alerts, and lets an agent propose POs that **only a human can approve**.")
    c1, c2, c3 = st.columns([2, 2, 1])
    up = c1.file_uploader("Event stream (JSONL). Leave empty for the demo stream.", type=["jsonl"])
    events = _parse(up.getvalue().decode("utf-8").splitlines()) if up else \
        _parse((ROOT / "data/inventory/demo_stream.jsonl").read_text(encoding="utf-8").splitlines())
    day = c2.slider("Replay the stream up to (December)", 2, 30, 15,
                    help="Moving this replays the stream from the start, so results are always reproducible.")
    role = c3.selectbox("Your role", ["planner", "buyer", "manager"])
    cutoff = START + timedelta(days=day - 1, hours=12)
    approved = [e for e in ss.inv_approved if datetime.fromisoformat(e["ts"]) <= cutoff]
    eng = run(_prefix(events, cutoff) + approved)
    now = cutoff
    agent = Agent(eng)
    agent.id_offset = len(ss.inv_approved)
    auto_props = agent.propose(now)
    asst = Assistant(eng, agent)
    cmd_result, a0 = None, ss.get("inv_analysis")
    if a0 and a0.action != "ASK":          # answer the command first, so a proposal it replaces is not shown twice
        asst.last_proposals = []
        cmd_result = asst.respond(a0, now)
    plan, _ = eng.plan(now.date())

    k = st.columns(5)
    k[0].metric("Events applied", eng.events_applied)
    k[1].metric("Duplicates ignored", eng.duplicates)
    k[2].metric("Malformed quarantined", len(eng.quarantine))
    k[3].metric("Orders LATE", sum(p["risk"] == "LATE" for p in plan.values()))
    k[4].metric("Orders AT RISK", sum(p["risk"] == "AT_RISK" for p in plan.values()))
    st.caption(f"As of {now:%d %b %Y %H:%M}")

    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Net availability by material**")
        rows = []
        for sku, m in MATERIALS.items():
            net = eng.net_availability(sku)
            rows.append({"material": m["name"], "unit": m["unit"], "on hand": eng.on_hand[sku],
                         "incoming": eng.incoming(sku), "allocated": eng.allocated(sku), "net": net,
                         "safety": m["safety"],
                         "status": "🔴 shortage" if net < 0 else "🟡 below safety" if net < m["safety"] else "🟢 ok"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.markdown("**Open orders: projected ship date vs CRD** (most urgent first)")
        orows = [{"order": oid, "customer": p["customer"], "CRD": p["crd"], "projected ship": p["projected_ship"],
                  "slack (days)": p["slack"], "risk": RISK_ICON[p["risk"]],
                  "waiting on": ", ".join(sorted(set(p["depends_on"]))) or "stock on hand"}
                 for oid, p in sorted(plan.items(), key=lambda x: x[1]["slack"])]
        st.dataframe(pd.DataFrame(orows), hide_index=True, width="stretch", height=300)
        with st.expander("Allocation rule (documented)"):
            st.markdown(f"""
* Open orders are served **earliest CRD first** (ties: earlier created, then order id).
* Each order line takes **on-hand stock first**, then **open POs in ETA order**.
* Anything still uncovered needs a **new PO**, assumed to arrive after the supplier lead time.
* Projected ship = latest material-ready date + {PROCESSING_DAYS} processing day.
* **LATE** if projected ship > CRD; **AT RISK** if slack ≤ {RISK_BUFFER_DAYS} days.
* Duplicate event ids are ignored; malformed events are quarantined and never change numbers.""")
    with right:
        st.markdown("**Alerts** (newest first)")
        shown = [a for a in reversed(eng.alerts) if role in a.audience or role == "manager"][:10]
        for a in shown:
            st.markdown(f"{KIND_ICON.get(a.kind, '•')} `{a.ts:%d %b %H:%M}` **{a.kind}**: {a.message}")
        if not shown:
            st.caption("No alerts for this role yet.")

    st.divider()
    b1, b2 = st.columns(2)
    with b1:
        st.markdown(f"**Briefing for the {role}** (every number checked against the data)")
        for text, facts in agent.briefing(role, now):
            ok, bad = Agent.grounded(text, facts)
            st.markdown(f"{'✅' if ok else '⚠️ ungrounded ' + str(bad)} {text}")
    with b2:
        st.markdown("**Agent purchase-order proposals** (nothing is ordered until you approve)")
        approver = st.text_input("Approver name", value="", placeholder="e.g. Priya (planner)")
        props = [p for p in auto_props if p.status == "PENDING" and p.sku not in ss.inv_rejected]
        if ss.inv_rejected:
            st.caption(f"Rejected by you: {', '.join(sorted(ss.inv_rejected))}")
        if not props:
            st.caption("No material shortfall right now, so no proposal.")
        for p in props:
            with st.container(border=True):
                st.markdown(f"**{p.id}** · {p.text}")
                a1, a2 = st.columns(2)
                if a1.button("✅ Approve", key=f"ap{p.id}{day}", disabled=not approver):
                    try:
                        ev = agent.approve(p.id, approver, now)
                        ss.inv_approved.append(ev)
                        ss.inv_emails[ev["payload"]["po_id"]] = dict(p.email)
                        st.rerun()
                    except ApprovalRequired as e:
                        st.error(str(e))
                if a2.button("Reject", key=f"rj{p.id}{day}", disabled=not approver):
                    ss.inv_rejected.add(p.sku)
                    st.rerun()
        for po_id, mail in ss.inv_emails.items():
            with st.expander(f"Draft email for {po_id} (not sent)"):
                st.text(f"To: {mail['to']}\nSubject: {mail['subject']}\n\n{mail['body']}")
                sure = st.checkbox("I have checked this email", key=f"chk{po_id}")
                if st.button("Send (simulated outbox)", key=f"send{po_id}", disabled=not sure or mail.get("sent")):
                    mail["sent"] = True
                    ss.inv_outbox.append({**mail, "at": now.isoformat()})
                    st.rerun()
                if mail.get("sent"):
                    st.success("Placed in the simulated outbox. No real email is sent by this demo.")

    st.divider()
    st.markdown("**Tell the agent what to do** · it reuses the ambiguity pipeline, so for a vague command like "
                "*restock the low items* it works out **which items** and **how much**, and asks only when the "
                "possible meanings would lead to different purchase orders.")
    stock_alerts = [a.message for a in reversed(eng.alerts) if a.kind in ("LOW_STOCK", "STOCKOUT_RISK")][:6]
    q1, q2 = st.columns([3, 2])
    q = q1.text_input("Command or question", placeholder="e.g. restock the low items · buy more paint · "
                                                         "when will the order arrive? · which orders are late?")
    reply_to = q2.selectbox("Replying to an alert? (used as context)", ["(no alert)"] + stock_alerts)
    ctx = st.text_input("Extra context (optional)", placeholder="e.g. just the minimum · cover the next two weeks")
    context = " ".join(x for x in ([reply_to] if reply_to != "(no alert)" else []) + [ctx] if x)
    if st.button("Send", disabled=not q):
        ss.inv_analysis = asst.ask(q, context, now)
        st.rerun()
    a = ss.get("inv_analysis")
    if a:
        with st.expander("How the agent read your command"):
            for line in a.explanation:
                st.text(line)
        if a.action == "ASK":
            with st.chat_message("assistant", avatar="🔀"):
                st.write(a.question)
                j = min((i for i in range(len(a.ambiguities)) if i not in a.chosen),
                        key=lambda i: a.ambiguities[i].confidence)
                amb = a.ambiguities[j]
                order = sorted(range(len(amb.interpretations)), key=lambda i: -amb.probs[i])
                for n, i in enumerate(order):
                    if st.button(f"({LETTERS[n]}) {amb.interpretations[i].label}", key=f"invopt{n}"):
                        ss.inv_analysis = asst.reply(a, LETTERS[n])
                        st.rerun()
        else:
            text, facts = cmd_result
            ok, bad = Agent.grounded(text, facts)
            with st.chat_message("assistant", avatar="📦"):
                st.write(text)
                st.caption("✅ every number is taken from the computed data" if ok else f"⚠️ ungrounded numbers: {bad}")
                for p in asst.last_proposals:
                    c1, c2 = st.columns(2)
                    if c1.button(f"✅ Approve {p.id}", key=f"cap{p.id}", disabled=not approver):
                        ev = agent.approve(p.id, approver, now)
                        ss.inv_approved.append(ev)
                        ss.inv_emails[ev["payload"]["po_id"]] = dict(p.email)
                        st.rerun()             # numbers update; the rest of the command stays on screen
                    if c2.button(f"Reject {p.id}", key=f"crj{p.id}", disabled=not approver):
                        ss.inv_analysis = None
                        st.rerun()
                if asst.last_proposals and not approver:
                    st.caption("Type an approver name above to approve. Nothing is ordered without it.")

    with st.expander(f"Quarantined events ({len(eng.quarantine)})"):
        st.dataframe(pd.DataFrame([{"reason": r, "raw": str(raw)[:120]} for raw, r in eng.quarantine]),
                     hide_index=True, width="stretch")
    if ss.inv_approved:
        with st.expander("Approval audit trail"):
            for e in ss.inv_approved:
                st.write(f"{e['ts']}: {e['payload']['po_id']} for {e['payload']['qty']} × {e['payload']['sku']} approved")
