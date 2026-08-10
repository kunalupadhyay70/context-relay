"""Streamlit chat UI.

This file contains no vendor names and no vendor-specific branches. The provider
dropdown is built from the registry; unconfigured adapters appear greyed out
rather than crashing on selection. `tests/test_no_provider_leakage.py` enforces
the first half of that claim mechanically.
"""

from __future__ import annotations

import os

import streamlit as st

from relay import db, engine, providers
from relay.auth import check_password, gate_configured
from relay.limits import is_at_limit, public_max_turns
from relay.context import builder
from relay.memory import store
from relay.models import Message, Packet

st.set_page_config(page_title="Context Relay", layout="wide")

_PUBLIC = os.environ.get("RELAY_PUBLIC", "").lower() in ("1", "true", "yes")

# --- password gate (public mode only) ---------------------------------------
# Runs before the DB block so unauthenticated visitors never create a session.

if _PUBLIC:
    if not gate_configured():
        st.title("ContextRelay")
        st.error("Demo access is not configured.")
        st.stop()
    if not st.session_state.get("authenticated"):
        st.title("ContextRelay")
        st.caption("Persistent conversational state across LLM providers.")
        st.info(
            "This hosted demo is access-controlled because it can connect to real model APIs."
        )
        _entered = st.text_input("Demo password:", type="password", key="_gate_pw")
        if st.button("Unlock Demo"):
            if check_password(_entered):
                st.session_state["authenticated"] = True
                st.rerun()
            else:
                st.error("Incorrect demo password.")
        st.stop()


@st.cache_resource
def _persistent_conn():
    return db.bootstrap()


if _PUBLIC:
    if "conn" not in st.session_state:
        st.session_state["conn"] = db.bootstrap(":memory:")
    conn = st.session_state["conn"]
else:
    conn = _persistent_conn()

project_id, default_conversation = db.get_or_create_default(conn)

# Resolve the active conversation BEFORE the sidebar reads from it. Doing this
# after meant that immediately following "New conversation" the sidebar metrics
# still described the previous one.
conversation_id = st.session_state.setdefault("conversation_id", default_conversation)

# --- sidebar ----------------------------------------------------------------

with st.sidebar:
    st.header("Session")

    all_names = providers.public_live_registered() if _PUBLIC else providers.registered()
    ready = set(providers.public_live_available() if _PUBLIC else providers.available())
    if not all_names:
        st.error("No adapters registered.")
        st.stop()
    if _PUBLIC and not ready:
        st.error(
            "No hosted providers are currently configured. "
            "Contact the demo administrator."
        )
        st.stop()

    def _label(name: str) -> str:
        return name if name in ready else f"{name} (no credentials)"

    choice = st.selectbox(
        "Provider",
        all_names,
        index=next((i for i, n in enumerate(all_names) if n in ready), 0),
        format_func=_label,
    )
    configured = choice in ready
    if not configured:
        st.warning(f"`{choice}` has no credentials configured. Set them in .env to enable it.")

    strategy = st.selectbox("Strategy", builder.STRATEGIES, index=0)
    budget = st.number_input(
        "Token budget", min_value=1_000, max_value=200_000,
        value=builder.DEFAULT_BUDGET, step=1_000,
    )
    k = st.number_input("k (last_k only)", min_value=2, max_value=200, value=20, step=2)

    st.divider()
    st.caption(f"project {project_id} · conversation {conversation_id}")
    turns = db.query_one(
        conn, "SELECT COUNT(*) AS n FROM messages WHERE conversation_id = ?",
        (conversation_id,),
    )
    st.metric("Messages stored", turns["n"] if turns else 0)
    if _PUBLIC:
        _tc = st.session_state.get("demo_turn_count", 0)
        _mx = public_max_turns()
        st.metric("Demo turns", f"{_tc}/{_mx}")

    last = db.query_one(
        conn,
        "SELECT * FROM context_packets WHERE conversation_id = ? ORDER BY id DESC LIMIT 1",
        (conversation_id,),
    )
    if last:
        st.metric("Last packet tokens", last["token_count"])
        st.caption(f"strategy `{last['strategy']}` · built in {last['build_ms']} ms")
        with st.expander("Last rendered packet"):
            st.code(last["rendered_text"] or "(empty)", language="text")

    if last and last["token_count"] > int(budget):
        st.warning(
            f"Last packet was {last['token_count']} tokens against a {int(budget)} budget. "
            "`full_transcript` does not fit to budget by design; that is what the "
            "later strategies are for."
        )

    st.divider()
    st.subheader("Memory")

    active = store.active_items(conn, project_id)
    st.metric("Active items", len(active))

    reuse = st.session_state.get("last_reuse_rate")
    if reuse is not None:
        st.metric("Key reuse (last extraction)", f"{reuse:.0%}")
        if reuse < 0.8:
            st.warning(
                "Below 80%. Two near-identical keys means supersession stops "
                "firing and both values stay active. Check the key list."
            )

    if active:
        with st.expander(f"Items ({len(active)})"):
            for it in active:
                st.markdown(f"**`{it.key}`** · {it.type} · importance {it.importance}")
                st.caption(it.title)

    pairs = store.superseded_pairs(conn, project_id)
    if pairs:
        with st.expander(f"Superseded ({len(pairs)})"):
            for old, new in pairs:
                st.markdown(f"`{old.key}` ~~{old.title}~~ → **{new.title}**")

    with st.expander("Key list (drift check)"):
        st.code(
            "\n".join(f"{k:<32} {s:<11} {n}" for k, s, n in store.key_list(conn, project_id))
            or "(no keys yet)",
            language="text",
        )

    if st.button("Extract now"):
        st.session_state["force_extract"] = True
        st.rerun()

    if st.button("New conversation"):
        st.session_state["conversation_id"] = db.create_conversation(
            conn, project_id, "Main"
        )
        st.rerun()

    st.divider()
    st.subheader("Artifacts")

    artifacts = db.get_all_artifacts(conn, project_id)
    if artifacts:
        for art in artifacts:
            cols = st.columns([3, 1])
            cols[0].caption(f"`{art.path}` v{art.version}")
            focused = bool(art.in_focus)
            new_focus = cols[1].checkbox(
                "focus", value=focused, key=f"art_focus_{art.id}"
            )
            if new_focus != focused:
                db.set_artifact_focus(conn, art.id, new_focus)
                st.rerun()
    else:
        st.caption("No artifacts yet.")

    with st.expander("Add / update artifact"):
        art_path = st.text_input("Path (e.g. README.md)", key="new_art_path")
        art_content = st.text_area("Content", key="new_art_content", height=120)
        if st.button("Save artifact") and art_path.strip():
            db.upsert_artifact(conn, project_id, art_path.strip(), art_content)
            st.success(f"Saved `{art_path.strip()}`")
            st.rerun()

# --- turn limit state (computed once per render, before any widget) ---------

_at_limit = _PUBLIC and is_at_limit(
    st.session_state.get("demo_turn_count", 0), public_max_turns()
)

# --- transcript -------------------------------------------------------------

st.title("Context Relay")
st.caption(
    "A context-management layer that extracts structured memory from conversation, "
    "assembles it into a token-budgeted packet, and hands it to each LLM call — "
    "so decisions survive a provider switch."
)

if _PUBLIC:
    st.info(
        "**Demo mode** — live cloud providers, isolated session per visitor.",
        icon="🔬",
    )
    _msg_count = turns["n"] if turns else 0
    with st.expander("Guided demo (60 seconds)", expanded=(_msg_count == 0)):
        st.markdown("**Step 1 — Tell it something about a project:**")
        st.code(
            "My stack is PostgreSQL for the database, Redis for caching, and we deploy to AWS."
        )
        st.code("We chose React and TypeScript for the frontend.")
        st.markdown("**Step 2 — Ask about what you told it:**")
        st.code("What database are we using?")
        st.caption(
            "The demo provider searches the context packet for lines matching your question's "
            "keywords and echoes the best match — proof that the packet is real."
        )
        st.markdown("**Step 3 — Open the Context Inspector** below the chat.")
        st.caption(
            "The Rendered Context tab shows every token passed to the provider. "
            "Token count grows with each turn — that is the full_transcript strategy at work."
        )
        st.divider()
        st.markdown("**Memory extraction** (sidebar → Memory section)")
        st.caption(
            "Fires automatically every 10 turns, or click **Extract now** in the sidebar. "
            "The demo provider skips extraction (it requires a real LLM for JSON output). "
            "With live credentials the Memory panel populates with keyed items — "
            "DECISION, FACT, PREFERENCE — which are then included in every subsequent packet."
        )
        st.caption("Use **New conversation** (sidebar) to reset the session.")

for row in db.get_messages(conn, conversation_id):
    msg = Message.from_row(row)
    with st.chat_message(msg.role):
        st.markdown(msg.content)
        if msg.provider:
            st.caption(f"{msg.provider} · {msg.model}")

# --- input ------------------------------------------------------------------

if _at_limit:
    st.warning("Demo session limit reached.")

prompt = st.chat_input(
    "Message" if configured else f"Configure {choice} to send messages",
    disabled=(not configured) or _at_limit,
)

if st.session_state.pop("force_extract", False):
    with st.spinner("Extracting memory..."):
        forced = engine.maybe_extract(conn, project_id, conversation_id, choice, force=True)
    if forced:
        st.session_state["last_reuse_rate"] = forced.reuse_rate
    st.rerun()

if prompt:
    # Hard limit check — must run before any provider or extraction call.
    if _PUBLIC and is_at_limit(
        st.session_state.get("demo_turn_count", 0), public_max_turns()
    ):
        st.error("Demo session limit reached.")
        st.stop()
    # Increment on submission (counts the attempt, not the success).
    if _PUBLIC:
        st.session_state["demo_turn_count"] = (
            st.session_state.get("demo_turn_count", 0) + 1
        )

    # A provider switch is exactly the moment the packet has to carry
    # everything: the incoming model has no other route to what was decided.
    switching = engine.last_provider(conn, conversation_id) not in (None, choice)
    try:
        if _PUBLIC:
            providers.assert_hosted_allowed(choice)
        provider = engine.get_provider(choice)
        if switching:
            with st.spinner("Switching provider, consolidating memory..."):
                before = engine.maybe_extract(
                    conn, project_id, conversation_id, choice, force=True
                )
            if before:
                st.session_state["last_reuse_rate"] = before.reuse_rate

        with st.spinner("Thinking..."):
            _reply, _packet, _usage = engine.run_turn(
                conn,
                conversation_id,
                provider,
                prompt,
                strategy=strategy,
                budget=int(budget),
                k=int(k),
            )
            st.session_state["last_packet"] = _packet

        result = engine.maybe_extract(conn, project_id, conversation_id, choice)
        if result:
            st.session_state["last_reuse_rate"] = result.reuse_rate
    except providers.ProviderError as e:
        st.error(str(e))
    st.rerun()

# --- inspector panel --------------------------------------------------------

packet: Packet | None = st.session_state.get("last_packet")
if packet:
    st.divider()
    st.subheader("Context Inspector")
    tab_overview, tab_memory, tab_artifacts, tab_rendered = st.tabs(
        ["Overview", "Memory", "Artifacts", "Rendered Context"]
    )

    with tab_overview:
        col1, col2, col3 = st.columns(3)
        col1.metric("Token count", packet.token_count)
        col2.metric("Budget", packet.budget)
        col3.metric(
            "Budget used",
            f"{packet.token_count / packet.budget:.0%}" if packet.budget else "—",
        )
        st.caption(
            f"strategy `{packet.strategy}` · window {packet.window_size}/{packet.history_size} "
            f"· built in {packet.build_ms} ms"
        )
        if packet.over_budget:
            st.warning(f"Packet exceeds budget by {packet.token_count - packet.budget} tokens.")
        if packet.section_tokens:
            st.bar_chart(packet.section_tokens)

    with tab_memory:
        mem_items = store.active_items(conn, project_id)
        if mem_items:
            for it in mem_items:
                hi = it.id in packet.selected_item_ids
                prefix = "**[in packet]**" if hi else ""
                st.markdown(
                    f"{prefix} `{it.key}` · {it.type} · importance {it.importance}  \n"
                    f"{it.title}"
                )
        else:
            st.caption("No active memory items.")

    with tab_artifacts:
        arts = db.get_all_artifacts(conn, project_id)
        if arts:
            for a in arts:
                in_packet = a.id in packet.artifact_ids
                st.markdown(
                    f"{'**[in packet]** ' if in_packet else ''}`{a.path}` "
                    f"v{a.version} · focus={'on' if a.in_focus else 'off'}"
                )
        else:
            st.caption("No artifacts.")

    with tab_rendered:
        st.caption(
            "Canonical audit rendering of the system context and dialogue content "
            "passed to the provider. The provider receives these as two separate "
            "arguments: `system=packet.system` (context only, no dialogue) and "
            "`turns=packet.turns` (structured role-tagged messages). "
            "This view concatenates both for readability."
        )
        st.code(packet.rendered_text or "(empty)", language="text")
