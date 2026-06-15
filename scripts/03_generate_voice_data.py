#!/usr/bin/env python3
"""Generate synthetic voice queries and split intent corpus."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gtts import gTTS

from src.config import AUDIO_DIR, CORPUS_DIR
from src.nlp.preprocess import load_corpus, save_corpus, train_val_split

VOICE_QUERIES = [
    ("where_is_library", "Where is the library?", "library_3rd"),
    ("student_lounge_3rd", "Where is the student lounge on the third floor?", "lounge_3rd"),
    ("classroom_303", "Where is Classroom 303?", "classroom_303"),
    ("library_sunday", "Is the library open on Sundays?", "library_3rd"),
    ("cafeteria_sunday", "Is the cafeteria open on Sundays?", "lounge_3rd"),
    ("quiet_study", "Find a quiet study area near the cafeteria.", "library_3rd"),
    ("auditorium_events", "Show me events at the auditorium today.", "auditorium_4th"),
    ("directions_303", "How do I get to Classroom 303?", "classroom_303"),
    ("student_services", "Where is Student Services?", "student_services_3rd"),
    ("prayer_room", "Where is the prayer room?", "prayer_room_3rd"),
    ("reception", "Where is reception?", "reception_ground"),
    ("photo_studio", "Where is the photo and video studio?", "photo_studio_4th"),
    ("first_aid", "Where is first aid?", "first_aid_3rd"),
    ("history_wall", "Tell me about the history wall.", "history_wall_4th"),
    ("dome_conference", "Where is the dome conference room?", "dome_conference"),
    ("classroom_410_events", "What events are in Classroom 410?", "classroom_410"),
    ("program_advisory", "Where is programme advisory?", "program_advisory_ground"),
    ("exams_office", "Where is the exams office?", "exams_4th"),
    ("lounge_2nd", "Where is the lounge on the second floor?", "lounge_2nd"),
    ("auditorium_directions", "How do I get to the auditorium?", "auditorium_4th"),
]

WHISPER_REFERENCES = []


def main():
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    transcripts_path = AUDIO_DIR / "transcripts.json"

    for file_id, text, location_id in VOICE_QUERIES:
        mp3_path = AUDIO_DIR / f"{file_id}.mp3"
        if not mp3_path.exists():
            tts = gTTS(text=text, lang="en")
            tts.save(str(mp3_path))
        WHISPER_REFERENCES.append({
            "file": mp3_path.name,
            "reference": text,
            "location_id": location_id,
        })

    with open(transcripts_path, "w", encoding="utf-8") as f:
        json.dump(WHISPER_REFERENCES, f, indent=2)

    # Split intent corpus
    corpus_path = CORPUS_DIR / "intent_train.json"
    if corpus_path.exists():
        corpus = load_corpus(corpus_path)
        train, val = train_val_split(corpus)
        save_corpus(train, CORPUS_DIR / "intent_train_split.json")
        save_corpus(val, CORPUS_DIR / "intent_val.json")
        print(f"Intent corpus: {len(train)} train, {len(val)} val")

    print(f"Generated {len(VOICE_QUERIES)} voice files in {AUDIO_DIR}")


if __name__ == "__main__":
    main()
