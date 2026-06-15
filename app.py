"""BSBI Campus Assistant — native Streamlit chat UI."""
from __future__ import annotations

import hashlib
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import streamlit as st

st.set_page_config(
    page_title="BSBI Campus Assistant",
    page_icon="🏫",
    layout="wide",
    initial_sidebar_state="expanded",
)

FLOOR_ORDER = ["Ground Level", "2nd Level", "3rd Level", "4th Level"]

STARTER_PROMPTS = [
    "Where is the library?",
    "Is the cafeteria open on Sundays?",
    "How do I get to Classroom 303?",
]

STATUS_READY = "Ready"
STATUS_THINKING = "Thinking..."


@st.cache_resource
def load_pipeline():
    from src.pipeline import CampusPipeline
    return CampusPipeline()


@st.cache_resource
def load_kb():
    from src.knowledge.retriever import KnowledgeBase
    return KnowledgeBase()


def init_session():
    defaults = {
        "messages": [],
        "last_location_id": None,
        "last_audio_hash": None,
        "app_status": STATUS_READY,
        "trigger_image_picker": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def set_status(status: str) -> None:
    st.session_state.app_status = status


def add_message(role: str, content: str, meta: dict | None = None):
    st.session_state.messages.append({"role": role, "content": content, "meta": meta or {}})


def render_location_card(card: dict) -> None:
    if not card:
        return
    with st.container(border=True):
        title = card.get("name", "Campus location")
        badges = []
        if card.get("floor"):
            badges.append(card["floor"])
        if card.get("group"):
            badges.append(card["group"])
        st.markdown(f"**{title}**")
        if badges:
            st.caption(" · ".join(badges))
        if card.get("summary"):
            st.write(card["summary"])
        if card.get("description"):
            st.write(card["description"])
        if card.get("opening_hours"):
            st.write("Opening hours")
            st.table(
                [{"Day": day, "Hours": hours} for day, hours in card["opening_hours"].items()]
            )
        if card.get("events") is not None:
            if card["events"]:
                st.write("Events")
                for event in card["events"]:
                    st.write(f"- {event['title']} — {event['date']} at {event['time']}")
            else:
                st.caption("No upcoming events listed.")
        if card.get("directions"):
            st.write(f"Directions: {card['directions']}")
        if card.get("map_reference"):
            st.write(f"Map reference: {card['map_reference']}")
        if card.get("confidence"):
            st.caption(f"Confidence: {card['confidence']}")


def render_header():
    with st.container(border=True):
        left, right = st.columns([4, 1])
        with left:
            st.title("BSBI Campus Assistant")
            st.caption("Locations · Hours · Events · Directions")
        with right:
            st.metric("Status", st.session_state.get("app_status", STATUS_READY))


def render_sidebar(kb):
    st.sidebar.markdown("### Campus")
    if st.sidebar.button("Clear chat", use_container_width=True, key="clear_chat"):
        st.session_state.messages = []
        st.session_state.last_location_id = None
        st.rerun()

    if st.session_state.last_location_id:
        loc = kb.get_by_id(st.session_state.last_location_id)
        if loc:
            st.sidebar.info(f"Talking about: {loc['display_name']}")

    floor_map: dict[str, list] = {f: [] for f in FLOOR_ORDER}
    for loc in kb.locations:
        floor = loc.get("floor", "Other")
        floor_map.setdefault(floor, []).append(loc)

    for floor in FLOOR_ORDER + [f for f in floor_map if f not in FLOOR_ORDER]:
        locs = floor_map.get(floor, [])
        if not locs:
            continue
        with st.sidebar.expander(floor, expanded=False):
            for loc in sorted(locs, key=lambda x: x["display_name"]):
                if st.button(
                    loc["display_name"],
                    key=f"browse_{loc['id']}",
                    use_container_width=True,
                ):
                    from src.response.formatter import build_response
                    resp = build_response("general_info", loc)
                    resp["card"] = {
                        "name": loc["display_name"],
                        "floor": loc["floor"],
                        "group": loc["group"],
                        "summary": loc["description"][:120],
                    }
                    st.session_state.last_location_id = loc["id"]
                    add_message("user", f"Tell me about {loc['display_name']}")
                    add_message("assistant", resp["message"], resp)
                    st.rerun()

    st.sidebar.markdown("---")
    st.sidebar.caption("Privacy: processing runs on this server. Voice and images are not stored permanently.")


def render_empty_state(pipeline):
    st.subheader("How can I help you today?")
    st.caption("Ask about campus locations, opening hours, events, or directions.")
    starter_options = [*STARTER_PROMPTS, "Upload a campus photo"]
    selected = st.pills(
        "Try one of these",
        starter_options,
        key="starter_pills",
        label_visibility="collapsed",
    )
    if selected in STARTER_PROMPTS:
        _handle_text_query(selected, pipeline)
    elif selected == "Upload a campus photo":
        st.info("Use the attach icon inside the message box below to upload a campus photo.")


def render_followup_chips(chips: list[str], msg_idx: int, pipeline):
    if not chips:
        return
    selected = st.pills(
        "Suggested follow-ups",
        chips,
        key=f"followup_pills_{msg_idx}_{len(st.session_state.messages)}",
        label_visibility="collapsed",
    )
    if selected:
        handle_chip(selected, pipeline)


def render_chat_thread(pipeline):
    with st.container(border=True):
        if not st.session_state.messages:
            render_empty_state(pipeline)
        else:
            for idx, msg in enumerate(st.session_state.messages):
                role = msg["role"]
                with st.chat_message("user" if role == "user" else "assistant"):
                    st.write(msg["content"])
                    if role == "assistant":
                        render_location_card(msg.get("meta", {}).get("card", {}))
                        chips = msg.get("meta", {}).get("followup_chips", [])
                        render_followup_chips(chips, idx, pipeline)


def _update_location(resp: dict) -> None:
    if resp.get("location_id"):
        st.session_state.last_location_id = resp["location_id"]


def _handle_text_query(text: str, pipeline, image=None) -> None:
    set_status(STATUS_THINKING)
    with st.status("Searching campus...", expanded=False) as status:
        resp = pipeline.process(
            text=text.strip() or None,
            image=image,
            last_location_id=st.session_state.last_location_id,
        )
        status.update(label="Done", state="complete")
    _update_location(resp)

    if image is not None:
        user_msg = "📷 [Image]"
        if text.strip():
            user_msg += f" {text.strip()}"
    else:
        user_msg = text.strip()

    add_message("user", user_msg)
    add_message("assistant", resp["message"], resp)
    set_status(STATUS_READY)
    st.rerun()


def _handle_audio_query(audio_bytes: bytes, pipeline) -> None:
    audio_hash = hashlib.md5(audio_bytes).hexdigest()
    if audio_hash == st.session_state.last_audio_hash:
        return

    st.session_state.last_audio_hash = audio_hash
    set_status(STATUS_THINKING)
    with st.status("Transcribing...", expanded=False) as status:
        resp = pipeline.process(
            audio=audio_bytes,
            last_location_id=st.session_state.last_location_id,
        )
        status.update(label="Done", state="complete")
    _update_location(resp)
    display = resp.get("transcript") or "[audio query]"
    add_message("user", f"🎤 {display}")
    add_message("assistant", resp["message"], resp)
    set_status(STATUS_READY)
    st.rerun()


def handle_chip(chip: str, pipeline):
    from src.response.templates import CHIP_TO_INTENT
    set_status(STATUS_THINKING)
    with st.status("Searching campus...", expanded=False) as status:
        if CHIP_TO_INTENT.get(chip) and st.session_state.last_location_id:
            resp = pipeline.process_chip(chip, st.session_state.last_location_id)
        else:
            resp = pipeline.process(
                text=chip,
                last_location_id=st.session_state.last_location_id,
            )
        status.update(label="Done", state="complete")
    _update_location(resp)
    add_message("user", chip)
    add_message("assistant", resp["message"], resp)
    set_status(STATUS_READY)
    st.rerun()


def render_composer(pipeline):
    with st.container(border=True):
        st.caption("Ask the assistant")

        st.caption("Attach a campus photo directly in the message box. Send with or without text.")
        recorded = None
        try:
            from audio_recorder_streamlit import audio_recorder
            recorded = audio_recorder(
                text="Tap to record / tap to stop",
                recording_color="#d71920",
                neutral_color="#6e6e73",
                icon_name="microphone",
                icon_size="lg",
            )
        except Exception:
            st.caption("Voice recording unavailable.")

        if recorded:
            set_status(STATUS_THINKING)
            _handle_audio_query(recorded, pipeline)

    chat_value = st.chat_input(
        "Ask about campus locations, hours, events, or directions...",
        key="composer_chat_input",
        accept_file=True,
        file_type=["png", "jpg", "jpeg"],
    )

    if chat_value:
        from src.vision.preprocess import load_image_for_clip

        if isinstance(chat_value, str):
            text = chat_value
            files = []
        else:
            text = getattr(chat_value, "text", "")
            files = getattr(chat_value, "files", None)
            if files is None and isinstance(chat_value, dict):
                files = chat_value.get("files", [])
            files = files or []

        image = None
        if files:
            uploaded = files[0]
            uploaded.seek(0)
            image = load_image_for_clip(uploaded)

        if text.strip() or image is not None:
            _handle_text_query(text, pipeline, image=image)

    if st.session_state.get("trigger_image_picker"):
        st.session_state.trigger_image_picker = False
        st.info("Use the attach icon inside the message box to upload a campus photo.")


def main():
    init_session()
    kb = load_kb()

    try:
        pipeline = load_pipeline()
    except Exception as e:
        st.error(
            f"Models not ready: {e}\n\n"
            "Please run the setup scripts first:\n"
            "`python scripts/02_build_faiss_index.py`\n"
            "`python scripts/04_train_intent_model.py`"
        )
        st.stop()

    render_header()
    render_sidebar(kb)
    render_chat_thread(pipeline)
    render_composer(pipeline)


if __name__ == "__main__":
    main()
