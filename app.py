"""Streamlit chat UI. Run: streamlit run app.py"""
import json
import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from agent import actions, config, data
from agent.graph import build_graph

st.set_page_config(page_title="Revenue Leakage Agent", page_icon="🕵️", layout="wide")


@st.cache_resource
def get_graph():
    return build_graph()  # one graph + MemorySaver shared across reruns


graph = get_graph()
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
cfg = {"configurable": {"thread_id": st.session_state.thread_id}}


def pending_approval():
    """The draft waiting at the approve node's interrupt, if any."""
    for task in graph.get_state(cfg).tasks:
        for intr in task.interrupts:
            return intr.value["draft"]
    return None


def run(payload):
    with st.spinner("Working..."):
        graph.invoke(payload, cfg)
    st.rerun()


# ---------- sidebar: trace and audit log ----------
values = graph.get_state(cfg).values
with st.sidebar:
    st.header("🕵️ Revenue Leakage Agent")
    st.caption(f"As-of date: {config.AS_OF_DATE} · Model: {config.OPENAI_MODEL}")
    if st.button("New conversation"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()
    if st.button("Reset sandbox"):
        actions.reset_sandbox()
        st.rerun()

    st.subheader("What the agent did")
    trace = values.get("trace", [])
    icons = {"answer": "🤔", "investigate": "🔎", "propose": "📝", "approve": "🛡️", "explain": "💡"}
    lines = []
    for step in trace[-25:]:
        if step["node"] == "question":
            lines.append(f"\n**💬 “{step['detail']}”**")
        else:
            lines.append(f"- {icons.get(step['node'], '•')} {step['detail']}")
    st.markdown("\n".join(lines) if lines else "_Nothing yet._")

    st.subheader("Action history")
    log = data.read_ledger("audit_log")
    labels = {
        "proposed": "📝 Proposed by the agent",
        "approved": "✅ Approved by you",
        "rejected": "❌ Rejected by you",
        "applied": "💾 Saved",
        "rolled_back": "↩️ Undone",
    }
    for e in reversed(log[-20:]):
        when = e["timestamp"][11:16]
        st.markdown(f"**{labels.get(e['event'], e['event'])}** · {when} UTC  \n{e['summary']}")
    if not log:
        st.caption("No actions yet.")

# ---------- chat ----------
st.title("Revenue Leakage Agent")
for msg in values.get("messages", []):
    if isinstance(msg, HumanMessage):
        st.chat_message("user").markdown(msg.content)
    elif isinstance(msg, AIMessage) and msg.content:
        st.chat_message("assistant").markdown(msg.content)

draft = pending_approval()
if draft:
    with st.chat_message("assistant"):
        with st.container(border=True):
            st.markdown(f"### ⚠️ Approval required · {draft['draft_id']}")
            st.markdown(f"**{draft['summary']}**")
            st.markdown(f"**Reason:** {draft['reason']}  \n**Impact:** {draft['impact']}")
            with st.expander("Record to be written"):
                st.code(json.dumps(draft["record"], indent=2), language="json")
            approve_col, reject_col, _ = st.columns([1, 1, 4])
            if approve_col.button("✅ Approve", type="primary", key=f"approve-{draft['draft_id']}"):
                run(Command(resume={"decision": "approve", "draft_id": draft["draft_id"], "source": "button"}))
            if reject_col.button("❌ Reject", key=f"reject-{draft['draft_id']}"):
                run(Command(resume={"decision": "reject", "draft_id": draft["draft_id"], "source": "button"}))

# Chat is disabled while an approval is pending: the buttons are the only way forward.
prompt = st.chat_input(
    "Approve or reject the pending action first" if draft else "Ask about plans, invoices or leakage...",
    disabled=bool(draft),
)
if prompt:
    st.chat_message("user").markdown(prompt)
    run({"messages": [HumanMessage(prompt)]})

if not values.get("messages"):
    st.info("Try: *Scan all plans for revenue leakage* · *What's wrong with P-110?* · *Fix the Northwind issue*")
