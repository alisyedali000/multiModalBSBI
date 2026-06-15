#!/usr/bin/env python3
"""Generate synthetic intent training corpus (Archive-style templates for BSBI)."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import AUDIO_DIR, CORPUS_DIR, KB_PATH

RANDOM_SEED = 42
random.seed(RANDOM_SEED)

LOCATION_INTENTS = [
    "find_location",
    "ask_hours",
    "find_event",
    "ask_directions",
    "general_info",
]

LOCATION_TEMPLATES = {
    "find_location": [
        "Where is {name}?",
        "Find {name}",
        "Can you tell me where {name} is?",
        "I need to find {name}",
        "How do I locate {name}?",
        "Point me to {name}",
        "I'm looking for {name}",
        "Show me {name}",
    ],
    "ask_hours": [
        "Is {name} open on Sundays?",
        "What are the opening hours of {name}?",
        "When does {name} close?",
        "Is {name} open today?",
        "What time does {name} open?",
        "Is {name} open on Saturday?",
        "Opening hours for {name}?",
    ],
    "find_event": [
        "Show me events at {name} today",
        "What events are happening at {name}?",
        "Any events at {name} this week?",
        "What's on at {name}?",
        "Events in {name} today",
    ],
    "ask_directions": [
        "How do I get to {name}?",
        "Directions to {name}",
        "Which way is {name}?",
        "How can I reach {name}?",
        "Guide me to {name}",
        "Route to {name}",
    ],
    "general_info": [
        "Tell me about {name}",
        "What is {name}?",
        "Describe {name}",
        "Give me information about {name}",
        "What can I do at {name}?",
    ],
}

BOT_IDENTITY_QUERIES = [
    "Who are you?",
    "What are you?",
    "What can you do?",
    "What do you do?",
    "Hello",
    "Hi there",
    "Hey",
    "Help",
    "Introduce yourself",
    "What's your name?",
    "Are you a chatbot?",
    "Tell me about yourself",
    "What is this assistant?",
    "How can you help me?",
    "What is CampusBot?",
]

IDENTIFY_IMAGE_QUERIES = [
    "What is this place?",
    "What room is this?",
    "Identify this location",
    "What building is this?",
    "Can you identify this from the photo?",
    "What is shown in this image?",
    "Where is this in the photo?",
    "Tell me what this picture is",
    "What campus location is this?",
    "Recognize this place",
]

OUT_OF_SCOPE_QUERIES = [
    "What's the weather today?",
    "Order me a pizza",
    "Who won the election?",
    "What is the capital of France?",
    "Tell me a joke",
    "How do I fix my laptop?",
    "What is machine learning?",
    "Book me a flight to Paris",
    "What's the stock price of Apple?",
    "Translate hello to Spanish",
    "Where is Harvard University?",
    "What courses does MIT offer?",
    "How do I apply to Oxford?",
    "What's the best restaurant in London?",
    "Play some music",
    "Set an alarm for 7am",
    "What's my horoscope?",
    "How tall is the Eiffel Tower?",
    "Who is the president?",
    "Write me a poem about cats",
    "What is quantum computing?",
    "How do I learn Python?",
    "What's the meaning of life?",
    "Can you do my homework?",
    "What's the latest football score?",
    "How much does a Tesla cost?",
    "Where can I buy groceries nearby?",
    "What time is it in Tokyo?",
    "How do I lose weight fast?",
    "Recommend a Netflix series",
    "What's the exchange rate for USD to EUR?",
    "How do I invest in stocks?",
    "What is the population of China?",
    "Tell me about World War 2",
    "How do I cook pasta?",
    "What's the best phone to buy?",
    "Where is the nearest hospital?",
    "How do I get a driving licence?",
    "What is photosynthesis?",
    "Who invented the telephone?",
    "How far is the moon?",
    "What is GDPR compliance?",
    "How do I start a business?",
    "What programming language should I learn?",
    "Where is Cambridge University?",
    "How do I renew my passport?",
    "What is the speed of light?",
    "Can you help me with my taxes?",
    "What's trending on Twitter?",
    "How do I meditate?",
    "What vitamins should I take?",
    "Where is the chemistry department?",
    "Book a hotel in Munich",
]

EXTRA_QUERIES = [
    ("Find a quiet study area near the cafeteria.", "find_location", "library_3rd"),
    ("Show me events at the student union today", "find_event", "lounge_3rd"),
    ("Where is the student union?", "find_location", "lounge_3rd"),
    ("Is the cafeteria open on Sundays?", "ask_hours", "lounge_3rd"),
    ("Where is the canteen?", "find_location", "lounge_3rd"),
    ("Where is programme advisory?", "find_location", "program_advisory_ground"),
    ("Where is the dome conference room?", "find_location", "dome_conference"),
    ("How do I get to Classroom 303?", "ask_directions", "classroom_303"),
    ("Where is first aid?", "find_location", "first_aid_3rd"),
    ("Tell me about the history wall.", "general_info", "history_wall_4th"),
    ("Where is the photo and video studio?", "find_location", "photo_studio_4th"),
    ("Where is the exams office?", "find_location", "exams_4th"),
    ("Where is the lounge on the second floor?", "find_location", "lounge_2nd"),
    ("How do I get to the auditorium?", "ask_directions", "auditorium_4th"),
    ("What events are in Classroom 410?", "find_event", "classroom_410"),
    ("Where is the prayer room?", "find_location", "prayer_room_3rd"),
    ("Where is Student Services?", "find_location", "student_services_3rd"),
    ("Where is reception?", "find_location", "reception_ground"),
    ("Where is the library?", "find_location", "library_3rd"),
    ("Where is the student lounge on the third floor?", "find_location", "lounge_3rd"),
    ("Is the library open on Sundays?", "ask_hours", "library_3rd"),
    ("Show me events at the auditorium today.", "find_event", "auditorium_4th"),
]

VOICE_QUERIES = [
    ("Where is the library?", "library_3rd"),
    ("Where is the student lounge on the third floor?", "lounge_3rd"),
    ("Where is Classroom 303?", "classroom_303"),
    ("Is the library open on Sundays?", "library_3rd"),
    ("Is the cafeteria open on Sundays?", "lounge_3rd"),
    ("Find a quiet study area near the cafeteria.", "library_3rd"),
    ("Show me events at the auditorium today.", "auditorium_4th"),
    ("How do I get to Classroom 303?", "classroom_303"),
    ("Where is Student Services?", "student_services_3rd"),
    ("Where is the prayer room?", "prayer_room_3rd"),
    ("Where is reception?", "reception_ground"),
    ("Where is the photo and video studio?", "photo_studio_4th"),
    ("Where is first aid?", "first_aid_3rd"),
    ("Tell me about the history wall.", "history_wall_4th"),
    ("Where is the dome conference room?", "dome_conference"),
    ("What events are in Classroom 410?", "classroom_410"),
    ("Where is programme advisory?", "program_advisory_ground"),
    ("Where is the exams office?", "exams_4th"),
    ("Where is the lounge on the second floor?", "lounge_2nd"),
    ("How do I get to the auditorium?", "auditorium_4th"),
]


def _record(text: str, intent: str, location_id: str | None = None) -> dict:
    return {"text": text, "intent": intent, "location_id": location_id}


def _intent_from_voice_text(text: str) -> str:
    text_l = text.lower()
    if "open" in text_l or "hours" in text_l or "sunday" in text_l or "saturday" in text_l:
        return "ask_hours"
    if "event" in text_l:
        return "find_event"
    if "how do i get" in text_l or "directions" in text_l:
        return "ask_directions"
    if "tell me about" in text_l or "describe" in text_l:
        return "general_info"
    return "find_location"


def _paraphrase(text: str) -> list[str]:
    variants = []
    replacements = [
        ("Where is", "Can you show me where"),
        ("Where is", "I need to find"),
        ("How do I get to", "Directions to"),
        ("Is the", "Is"),
        ("Show me events at", "What events are at"),
        ("Tell me about", "What can you tell me about"),
    ]
    for old, new in replacements:
        if old.lower() in text.lower():
            variants.append(text.replace(old, new))
    return variants[:2]


def load_locations() -> list[dict]:
    with open(KB_PATH, encoding="utf-8") as f:
        data = json.load(f)
    return data["locations"]


def generate_corpus() -> list[dict]:
    locations = load_locations()
    records: list[dict] = []

    for loc in locations:
        name = loc["display_name"]
        loc_id = loc["id"]
        for intent in LOCATION_INTENTS:
            for template in LOCATION_TEMPLATES[intent]:
                for _ in range(2):
                    records.append(_record(template.format(name=name), intent, loc_id))
        for alias in loc.get("aliases", [])[:3]:
            records.append(_record(f"Where is the {alias}?", "find_location", loc_id))
            records.append(_record(f"How do I get to the {alias}?", "ask_directions", loc_id))

    for text, intent, loc_id in EXTRA_QUERIES:
        records.append(_record(text, intent, loc_id))

    for text, loc_id in VOICE_QUERIES:
        intent = _intent_from_voice_text(text)
        records.append(_record(text, intent, loc_id))
        for variant in _paraphrase(text):
            records.append(_record(variant, intent, loc_id))

    transcripts_path = AUDIO_DIR / "transcripts.json"
    if transcripts_path.exists():
        with open(transcripts_path, encoding="utf-8") as f:
            transcripts = json.load(f)
        for entry in transcripts:
            ref = entry["reference"]
            loc_id = entry.get("location_id")
            intent = _intent_from_voice_text(ref)
            records.append(_record(ref, intent, loc_id))
            for variant in _paraphrase(ref):
                records.append(_record(variant, intent, loc_id))

    for query in BOT_IDENTITY_QUERIES:
        for _ in range(2):
            records.append(_record(query, "bot_identity", None))

    for query in IDENTIFY_IMAGE_QUERIES:
        for _ in range(2):
            records.append(_record(query, "identify_image", None))

    for query in OUT_OF_SCOPE_QUERIES:
        for _ in range(2):
            records.append(_record(query, "out_of_scope", None))

    random.shuffle(records)
    return records


def main():
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    records = generate_corpus()
    train_path = CORPUS_DIR / "intent_train.json"
    with open(train_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    from collections import Counter

    counts = Counter(r["intent"] for r in records)
    print(f"Wrote {len(records)} examples to {train_path}")
    for intent in sorted(counts):
        print(f"  {intent}: {counts[intent]}")


if __name__ == "__main__":
    main()
