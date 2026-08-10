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

# Resolved once here so both the sidebar and the chat handler can use it.
_packet: Packet | None = st.session_state.get("last_packet")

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
        with st.expander("Context Inspector", expanded=False):
            _c1, _c2, _c3 = st.columns(3)
            _c1.metric("Tokens", last["token_count"])
            if _packet:
                _c2.metric("Budget", _packet.budget)
                _c3.metric(
                    "Used",
                    f"{_packet.token_count / _packet.budget:.0%}" if _packet.budget else "—",
                )
                if _packet.over_budget:
                    st.warning(
                        f"Over budget by {_packet.token_count - _packet.budget} tokens."
                    )
            st.caption(
                f"strategy `{last['strategy']}` · "
                f"built in {last['build_ms']} ms"
            )
            if _packet and _packet.section_tokens:
                st.bar_chart(_packet.section_tokens)

            st.markdown("**Memory in packet**")
            _mem = store.active_items(conn, project_id)
            _sel = _packet.selected_item_ids if _packet else set()
            if _mem:
                for _it in _mem:
                    _tag = " · `[in packet]`" if _it.id in _sel else ""
                    st.caption(f"`{_it.key}` · {_it.type}{_tag}  \n{_it.title}")
            else:
                st.caption("No active memory items.")

            st.markdown("**Artifacts in packet**")
            _arts = db.get_all_artifacts(conn, project_id)
            _art_ids = _packet.artifact_ids if _packet else set()
            if _arts:
                for _a in _arts:
                    _tag = " · `[in packet]`" if _a.id in _art_ids else ""
                    st.caption(f"`{_a.path}` v{_a.version}{_tag}")
            else:
                st.caption("No artifacts.")

            st.markdown("**Rendered context**")
            st.code(last["rendered_text"] or "(empty)", language="text")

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

for row in db.get_messages(conn, conversation_id):
    msg = Message.from_row(row)
    with st.chat_message(msg.role):
        st.markdown(msg.content)
        if msg.provider:
            st.caption(f"{msg.provider} · {msg.model}")

# --- input ------------------------------------------------------------------

# Show any error that was stored during the previous run (survives st.rerun).
if "_chat_error" in st.session_state:
    st.error(st.session_state.pop("_chat_error"))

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
        st.session_state["_chat_error"] = "Demo session limit reached."
        st.rerun()

    # Increment on submission (counts the attempt, not the success).
    if _PUBLIC:
        st.session_state["demo_turn_count"] = (
            st.session_state.get("demo_turn_count", 0) + 1
        )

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
            _reply, _new_packet, _usage = engine.run_turn(
                conn,
                conversation_id,
                provider,
                prompt,
                strategy=strategy,
                budget=int(budget),
                k=int(k),
            )
            st.session_state["last_packet"] = _new_packet

        result = engine.maybe_extract(conn, project_id, conversation_id, choice)
        if result:
            st.session_state["last_reuse_rate"] = result.reuse_rate
        st.rerun()
    except providers.ProviderError as e:
        st.session_state["_chat_error"] = str(e)
        st.rerun()
    except Exception as e:
        st.session_state["_chat_error"] = f"Unexpected error: {type(e).__name__}: {e}"
        st.rerun()
