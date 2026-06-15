"""Natural-language templates for intent-aware responses."""
from __future__ import annotations

from typing import Any

DAY_ALIASES = {
    "monday": "mon-fri", "tuesday": "mon-fri", "wednesday": "mon-fri",
    "thursday": "mon-fri", "friday": "mon-fri",
    "saturday": "sat", "sunday": "sun", "weekend": "sat",
}

BOT_IDENTITY_MESSAGE = (
    "I'm the BSBI Campus Assistant — your smart guide to campus locations, "
    "opening hours, events, and directions. Ask me by typing, speaking, or uploading a photo!"
)

BOT_IDENTITY_CHIPS = [
    "Where is the library?",
    "Where is the auditorium?",
    "Is the cafeteria open on Sundays?",
]

OUT_OF_SCOPE_MESSAGE = (
    "I can only help with BSBI campus locations — finding rooms, opening hours, "
    "events, and directions. Try asking about a campus building or upload a campus photo."
)

OUT_OF_SCOPE_CHIPS = [
    "Where is the library?",
    "Where is reception?",
    "Is the cafeteria open on Sundays?",
]

UNKNOWN_IMAGE_CHIPS = [
    "Where is the library?",
    "Where is the auditorium?",
    "Where is reception?",
]


def format_unknown_image_reply(confidence: float, reason: str, best_guess: dict | None = None) -> str:
    pct = int(confidence * 100)
    if reason == "not_campus":
        lead = (
            "This doesn't look like a BSBI campus photo — it may be from outside the campus "
            "or a generic stock image."
        )
    elif reason == "ambiguous":
        lead = (
            f"I'm not confident enough to identify this image — the top matches are too close "
            f"(best match: {pct}%)."
        )
    else:
        lead = (
            f"I don't recognise this as a BSBI campus location (best match: {pct}%, "
            f"below my confidence threshold)."
        )
    hint = (
        " Please upload a photo of a campus room, hallway, or signage, "
        "or type your question below."
    )
    if best_guess and pct >= 50:
        return lead + f" Closest guess: {best_guess['display_name']} on {best_guess['floor']}." + hint
    return lead + hint


def _hours_text(hours: dict[str, str]) -> str:
    parts = []
    labels = {"mon-fri": "Monday to Friday", "sat": "Saturday", "sun": "Sunday"}
    for key, label in labels.items():
        val = hours.get(key, "unknown")
        parts.append(f"{label}: {val}")
    return "; ".join(parts)


def _highlight_day(query: str, hours: dict[str, str]) -> str | None:
    q = query.lower()
    for day, key in DAY_ALIASES.items():
        if day in q:
            return hours.get(key, "unknown")
    return None


def format_hours_reply(loc: dict[str, Any], query: str = "") -> str:
    name = loc["display_name"]
    hours = loc["opening_hours"]
    highlight = _highlight_day(query, hours)
    if highlight is not None:
        if highlight == "closed":
            return f"{name} is closed on the day you asked about."
        return f"{name} is open {highlight} on the day you asked about."
    return f"{name} opening hours — {_hours_text(hours)}."


def format_location_reply(loc: dict[str, Any]) -> str:
    return (
        f"{loc['display_name']} is on the {loc['floor']} "
        f"({loc['group']}). {loc['description'].split('.')[0]}."
    )


def format_directions_reply(loc: dict[str, Any]) -> str:
    return (
        f"To reach {loc['display_name']}: {loc['directions']} "
        f"Map reference: {loc['map_reference']}."
    )


def format_events_reply(loc: dict[str, Any]) -> str:
    events = loc.get("events", [])
    if not events:
        return f"There are no upcoming events listed for {loc['display_name']}."
    lines = [f"{e['title']} on {e['date']} at {e['time']}" for e in events]
    return f"Upcoming events at {loc['display_name']}: " + "; ".join(lines) + "."


def format_general_reply(loc: dict[str, Any], query: str = "") -> str:
    if query.lower().strip() in ("tell me more", "what is this?"):
        return (
            f"Here's more about {loc['display_name']} on the {loc['floor']}: "
            f"{loc['description']} Use the buttons below for hours, directions, or events."
        )
    return f"{loc['display_name']} — {loc['description']}"


def format_identify_reply(loc: dict[str, Any], confidence: float) -> str:
    pct = int(confidence * 100)
    return (
        f"This looks like {loc['display_name']} on the {loc['floor']} "
        f"({pct}% confidence)."
    )


FOLLOWUP_CHIPS = {
    "find_location": ["Opening hours", "Directions", "Events", "Tell me more"],
    "ask_hours": ["Directions", "Events", "Where is it?"],
    "find_event": ["Opening hours", "Directions", "Tell me more"],
    "ask_directions": ["Opening hours", "Events", "Tell me more"],
    "general_info": ["Opening hours", "Directions", "Events"],
    "identify_image": ["What is this?", "Opening hours", "How do I get there?", "Any events?"],
    "bot_identity": BOT_IDENTITY_CHIPS,
    "out_of_scope": OUT_OF_SCOPE_CHIPS,
    "unknown_image": UNKNOWN_IMAGE_CHIPS,
}

CHIP_TO_INTENT = {
    "Opening hours": "ask_hours",
    "Directions": "ask_directions",
    "Events": "find_event",
    "Tell me more": "general_info",
    "What is this?": "general_info",
    "How do I get there?": "ask_directions",
    "Any events?": "find_event",
    "Where is it?": "find_location",
}
