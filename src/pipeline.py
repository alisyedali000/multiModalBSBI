"""End-to-end multimodal pipeline orchestration."""
from __future__ import annotations

from typing import Any

from src.config import (
    FUSION_CANDIDATE_TOP_K,
    FUSION_CLIP_TRUST_THRESHOLD,
    FUSION_OVERRIDE_THRESHOLD,
)
from src.fusion.fusion_mlp import FusionPredictor
from src.knowledge.retriever import ENTITY_MATCH_THRESHOLD, KnowledgeBase
from src.nlp.intent_classifier import IntentClassifier
from src.response.formatter import (
    build_meta_response,
    build_out_of_scope_response,
    build_response,
    build_unknown_image_response,
    intent_from_chip,
)
from src.vision.clip_faiss import ClipFaissRetriever
from src.vision.preprocess import load_image_for_clip


class CampusPipeline:
    def __init__(self):
        self.kb = KnowledgeBase()
        self.vision = ClipFaissRetriever()
        self.vision.load()
        self.nlp = IntentClassifier()
        location_ids = [loc["id"] for loc in self.kb.locations]
        self.fusion = FusionPredictor(location_ids)

    def _bind_location(
        self,
        transcript: str,
        intent_result: dict[str, Any],
        last_location_id: str | None,
    ) -> tuple[dict | None, str | None]:
        """Attach a KB location when the classifier intent needs one."""
        location = intent_result.get("location")
        location_id = intent_result.get("location_id")
        loc_score = float(intent_result.get("location_score", 0.0))

        loc, score = self.kb.extract_location(transcript, min_score=ENTITY_MATCH_THRESHOLD)
        if loc and score >= ENTITY_MATCH_THRESHOLD:
            return loc, loc["id"]

        if location and loc_score >= ENTITY_MATCH_THRESHOLD:
            return location, location_id

        if last_location_id and self.kb.is_short_followup(transcript):
            return self.kb.get_by_id(last_location_id), last_location_id

        if last_location_id and self._uses_context_pronoun(transcript):
            return self.kb.get_by_id(last_location_id), last_location_id

        return None, None

    @staticmethod
    def _uses_context_pronoun(transcript: str) -> bool:
        text_l = transcript.lower()
        return any(w in text_l for w in ["there", "this place", "this room", " it"])

    def _fusion_candidates(
        self,
        vision_result: dict,
        transcript: str,
        location_id: str | None,
    ) -> list[str]:
        candidates: list[str] = []
        for match in vision_result.get("top_matches", [])[:FUSION_CANDIDATE_TOP_K]:
            lid = match.get("location_id")
            if lid:
                candidates.append(lid)
        for loc, _ in self.kb.extract_location_candidates(
            transcript, top_k=FUSION_CANDIDATE_TOP_K
        ):
            candidates.append(loc["id"])
        if location_id:
            candidates.append(location_id)
        return list(dict.fromkeys(candidates))

    def _apply_fusion(
        self,
        clip_emb,
        bert_emb,
        vision_result: dict,
        transcript: str,
        location: dict | None,
        location_id: str | None,
        confidence: float,
    ) -> tuple[dict | None, str | None, float]:
        clip_conf = float(vision_result.get("confidence", 0.0))
        clip_id = vision_result.get("location_id")
        kb_loc, kb_score = self.kb.extract_location(transcript, min_score=ENTITY_MATCH_THRESHOLD)

        if (
            clip_conf >= FUSION_CLIP_TRUST_THRESHOLD
            and clip_id
            and (kb_loc is None or kb_loc["id"] == clip_id)
        ):
            return location, location_id, confidence

        candidates = self._fusion_candidates(vision_result, transcript, location_id)
        fused_id, fused_conf = self.fusion.predict(clip_emb, bert_emb, candidates=candidates)
        if not fused_id or fused_conf < FUSION_OVERRIDE_THRESHOLD:
            return location, location_id, confidence

        fused_loc = self.kb.get_by_id(fused_id)
        if not fused_loc:
            return location, location_id, confidence

        if location is None or fused_conf > confidence:
            return fused_loc, fused_id, fused_conf
        return location, location_id, confidence

    def _resolve_text_query(
        self,
        transcript: str,
        last_location_id: str | None,
        forced_intent: str | None = None,
    ) -> tuple[str, dict | None, str | None, float]:
        """Determine intent from DistilBERT; bind location from KB context only."""
        intent_result = self.nlp.predict(transcript)
        intent = forced_intent or intent_result["intent"]
        confidence = float(intent_result.get("confidence", 0.0))

        if intent in ("bot_identity", "out_of_scope"):
            return intent, None, None, confidence

        location, location_id = self._bind_location(transcript, intent_result, last_location_id)
        return intent, location, location_id, confidence

    def process(
        self,
        text: str | None = None,
        image=None,
        audio=None,
        last_location_id: str | None = None,
        forced_intent: str | None = None,
    ) -> dict[str, Any]:
        transcript = (text or "").strip()
        if audio is not None:
            from src.speech.whisper_asr import WhisperASR
            asr = WhisperASR.get_instance()
            transcript = asr.transcribe_text(audio)
            if not transcript:
                return {
                    "message": "I couldn't transcribe the audio. Please try again or type your question.",
                    "card": {},
                    "intent": "general_info",
                    "location_id": last_location_id,
                    "followup_chips": [],
                    "confidence": 0.0,
                    "transcript": "",
                }

        intent = "identify_image"
        location = None
        location_id = None
        confidence = 0.0
        clip_emb = None
        bert_emb = None

        if transcript:
            intent, location, location_id, confidence = self._resolve_text_query(
                transcript, last_location_id, forced_intent
            )

            if intent == "bot_identity":
                response = build_meta_response()
                response["transcript"] = transcript
                return response

            if intent == "out_of_scope":
                response = build_out_of_scope_response(confidence)
                response["transcript"] = transcript
                return response

            bert_emb = self.nlp.get_embedding(transcript).numpy()

        vision_accepted = False
        if image is not None:
            vision_result = self.vision.query_image(image, top_k=3)
            vision_accepted = bool(vision_result.get("accepted"))
            clip_emb = self.vision.encode_image(load_image_for_clip(image)).squeeze()

            if not vision_accepted:
                if not transcript:
                    response = build_unknown_image_response(
                        confidence=vision_result.get("confidence", 0.0),
                        rejection_reason=vision_result.get("rejection_reason", "low_confidence"),
                        best_guess=vision_result.get("best_guess"),
                    )
                    response["transcript"] = transcript
                    return response
            elif vision_result.get("location"):
                if not transcript:
                    location = vision_result["location"]
                    location_id = vision_result["location_id"]
                    confidence = vision_result["confidence"]
                    intent = "identify_image"
                elif intent == "identify_image":
                    location = vision_result["location"]
                    location_id = vision_result["location_id"]
                    confidence = vision_result["confidence"]

        if image is not None and transcript and vision_accepted:
            location, location_id, confidence = self._apply_fusion(
                clip_emb,
                bert_emb,
                vision_result,
                transcript,
                location,
                location_id,
                confidence,
            )

        response = build_response(intent, location, transcript, confidence)
        response["transcript"] = transcript
        return response

    def process_chip(self, chip: str, last_location_id: str | None) -> dict[str, Any]:
        intent = intent_from_chip(chip)
        if not intent or not last_location_id:
            return build_response("general_info", None)
        location = self.kb.get_by_id(last_location_id)
        return build_response(intent, location, chip, 1.0)
