"""Intent-aware response formatting — surfaces only relevant KB fields."""
from __future__ import annotations

from typing import Any

from src.response.templates import (
    BOT_IDENTITY_CHIPS,
    BOT_IDENTITY_MESSAGE,
    CHIP_TO_INTENT,
    FOLLOWUP_CHIPS,
    OUT_OF_SCOPE_CHIPS,
    OUT_OF_SCOPE_MESSAGE,
    UNKNOWN_IMAGE_CHIPS,
    format_directions_reply,
    format_events_reply,
    format_general_reply,
    format_hours_reply,
    format_identify_reply,
    format_location_reply,
    format_unknown_image_reply,
)


def build_unknown_image_response(
    confidence: float = 0.0,
    rejection_reason: str = "low_confidence",
    best_guess: dict | None = None,
) -> dict[str, Any]:
    return {
        "message": format_unknown_image_reply(confidence, rejection_reason, best_guess),
        "card": {},
        "intent": "unknown_image",
        "location_id": None,
        "followup_chips": UNKNOWN_IMAGE_CHIPS,
        "confidence": confidence,
    }


def build_meta_response() -> dict[str, Any]:
    return {
        "message": BOT_IDENTITY_MESSAGE,
        "card": {},
        "intent": "bot_identity",
        "location_id": None,
        "followup_chips": BOT_IDENTITY_CHIPS,
        "confidence": 1.0,
    }


def build_out_of_scope_response(confidence: float = 0.0) -> dict[str, Any]:
    return {
        "message": OUT_OF_SCOPE_MESSAGE,
        "card": {},
        "intent": "out_of_scope",
        "location_id": None,
        "followup_chips": OUT_OF_SCOPE_CHIPS,
        "confidence": confidence,
    }


def build_response(
    intent: str,
    location: dict[str, Any] | None,
    query: str = "",
    confidence: float = 0.0,
) -> dict[str, Any]:
    if intent == "bot_identity":
        return build_meta_response()

    if intent == "out_of_scope":
        return build_out_of_scope_response(confidence)

    if location is None:
        return {
            "message": "I couldn't find a matching campus location. Try rephrasing or upload a clearer photo.",
            "card": {},
            "intent": intent,
            "location_id": None,
            "followup_chips": ["Where is the library?", "Find a lounge", "Campus map"],
            "confidence": confidence,
        }

    loc_id = location["id"]
    card: dict[str, Any] = {"name": location["display_name"], "floor": location["floor"]}

    if intent == "find_location":
        message = format_location_reply(location)
        card.update({"group": location["group"], "summary": location["description"][:120]})
    elif intent == "ask_hours":
        message = format_hours_reply(location, query)
        card["opening_hours"] = location["opening_hours"]
    elif intent == "find_event":
        message = format_events_reply(location)
        card["events"] = location.get("events", [])
    elif intent == "ask_directions":
        message = format_directions_reply(location)
        card.update({"directions": location["directions"], "map_reference": location["map_reference"]})
    elif intent == "general_info":
        message = format_general_reply(location, query)
        card["description"] = location["description"]
    elif intent == "identify_image":
        message = format_identify_reply(location, confidence)
        card.update({"group": location["group"], "confidence": f"{int(confidence * 100)}%"})
    else:
        message = format_general_reply(location, query)
        card["description"] = location["description"]

    chips = FOLLOWUP_CHIPS.get(intent, FOLLOWUP_CHIPS["general_info"])
    return {
        "message": message,
        "card": card,
        "intent": intent,
        "location_id": loc_id,
        "followup_chips": chips,
        "confidence": confidence,
    }


def intent_from_chip(chip: str) -> str | None:
    return CHIP_TO_INTENT.get(chip)
