"""Knowledge base loading and location lookup."""
from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from src.config import KB_PATH

ENTITY_MATCH_THRESHOLD = 0.55
WEAK_MATCH_THRESHOLD = 0.35

SHORT_FOLLOWUP_RE = re.compile(
    r"^(?:tell me\s+)?(?:directions?|events?|opening hours|hours|tell me more|where is it)\.?$",
    re.IGNORECASE,
)

META_QUESTION_RE = re.compile(
    r"^(?:who are you|what are you|what can you do|what do you do|hello|hi|hey|help"
    r"|introduce yourself|your name)\??$",
    re.IGNORECASE,
)

DIRECTION_KEYWORDS = [
    "direction", "directions", "how do i get", "how do i reach", "how to get",
    "how to reach", "way to", "get to", "reach", "navigate", "map reference",
    "how can i find", "route to",
]


class KnowledgeBase:
    def __init__(self, kb_path: Path | None = None):
        path = kb_path or KB_PATH
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        self.locations: list[dict[str, Any]] = data["locations"]
        self.by_id = {loc["id"]: loc for loc in self.locations}
        self.by_folder = {loc["dataset_folder"]: loc for loc in self.locations}

    def get_by_id(self, location_id: str) -> dict[str, Any] | None:
        return self.by_id.get(location_id)

    def get_by_folder(self, folder: str) -> dict[str, Any] | None:
        return self.by_folder.get(folder)

    def all_groups(self) -> dict[str, list[dict[str, Any]]]:
        groups: dict[str, list[dict[str, Any]]] = {}
        for loc in self.locations:
            groups.setdefault(loc["group"], []).append(loc)
        return groups

    def clip_text(self, loc: dict[str, Any]) -> str:
        return (
            f"{loc['group']} > {loc['display_name']} on {loc['floor']}, "
            f"{loc['category']}: {loc['description']}"
        )

    def is_meta_question(self, text: str) -> bool:
        return bool(META_QUESTION_RE.match(text.strip()))

    def is_short_followup(self, text: str) -> bool:
        return bool(SHORT_FOLLOWUP_RE.match(text.strip()))

    def has_direction_keywords(self, text: str) -> bool:
        text_l = text.lower()
        return any(kw in text_l for kw in DIRECTION_KEYWORDS)

    def _score_match(self, query: str, loc: dict[str, Any]) -> float:
        query_l = query.lower().strip()
        candidates = [
            loc["name"],
            loc["display_name"],
            loc["dataset_folder"].split("/")[-1],
            *loc.get("aliases", []),
            f"{loc['name']} {loc['floor']}",
        ]
        best = 0.0
        for cand in candidates:
            cand_l = cand.lower()
            if len(cand_l) >= 4 and (cand_l in query_l or query_l in cand_l):
                best = max(best, 0.95)
            best = max(best, SequenceMatcher(None, query_l, cand_l).ratio())
        return best

    def extract_location(
        self,
        text: str,
        min_score: float = ENTITY_MATCH_THRESHOLD,
    ) -> tuple[dict[str, Any] | None, float]:
        if not text or not text.strip():
            return None, 0.0

        if self.is_short_followup(text):
            return None, 0.0

        text_l = text.lower()
        floor_hint = None
        floor_patterns = {
            "ground": "Ground Level",
            "1st": "Ground Level",
            "2nd": "2nd Level",
            "second": "2nd Level",
            "3rd": "3rd Level",
            "third": "3rd Level",
            "4th": "4th Level",
            "fourth": "4th Level",
        }
        for key, floor in floor_patterns.items():
            if key in text_l:
                floor_hint = floor
                break

        scored = []
        for loc in self.locations:
            score = self._score_match(text, loc)
            if floor_hint and loc["floor"] == floor_hint:
                score += 0.15
            if score >= min_score:
                scored.append((score, loc))

        if not scored:
            return None, 0.0
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[0][1], min(scored[0][0], 1.0)

    def extract_location_candidates(
        self,
        text: str,
        top_k: int = 3,
        min_score: float = WEAK_MATCH_THRESHOLD,
    ) -> list[tuple[dict[str, Any], float]]:
        if not text or not text.strip() or self.is_short_followup(text):
            return []

        text_l = text.lower()
        floor_hint = None
        floor_patterns = {
            "ground": "Ground Level",
            "1st": "Ground Level",
            "2nd": "2nd Level",
            "second": "2nd Level",
            "3rd": "3rd Level",
            "third": "3rd Level",
            "4th": "4th Level",
            "fourth": "4th Level",
        }
        for key, floor in floor_patterns.items():
            if key in text_l:
                floor_hint = floor
                break

        scored = []
        for loc in self.locations:
            score = self._score_match(text, loc)
            if floor_hint and loc["floor"] == floor_hint:
                score += 0.15
            if score >= min_score:
                scored.append((loc, min(score, 1.0)))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def resolve_followup_intent(self, text: str) -> str | None:
        text_l = text.lower().strip()
        if self.has_direction_keywords(text_l):
            return "ask_directions"
        if any(w in text_l for w in ["hour", "open", "close", "sunday", "weekend"]):
            return "ask_hours"
        if any(w in text_l for w in ["event", "happening", "today", "schedule"]):
            return "find_event"
        if any(w in text_l for w in ["what is", "tell me about", "describe", "about this", "tell me more"]):
            return "general_info"
        if any(w in text_l for w in ["where is", "find", "locate", "which floor", "need to go", "i need to go"]):
            return "find_location"
        return None
