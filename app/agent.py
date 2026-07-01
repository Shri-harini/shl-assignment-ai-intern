"""Core agent logic: retrieval, LLM calls, and response validation."""

from __future__ import annotations

import asyncio
import json
import logging
import re

from openai import OpenAI

from app.catalog import Assessment, build_name_index, build_url_index
from app.config import (
    GROQ_API_KEY,
    GROQ_BASE_URL,
    MODEL_LIGHT,
    MODEL_POWERFUL,
    TOP_K_RECOMMEND,
    TOP_K_RETRIEVAL,
)
from app.conversation import count_turns, get_last_user_message, get_user_text
from app.prompts import (
    RETRIEVAL_CONTEXT_TEMPLATE,
    SYSTEM_PROMPT,
    format_retrieved_assessments,
)
from app.ranking import (
    is_detailed_enough_for_recommendation,
    rank_assessments,
    should_clarify_first,
)
from app.retrieval import RetrievalEngine
from app.schemas import ChatResponse, Recommendation

logger = logging.getLogger(__name__)

OFF_TOPIC_PATTERNS = [
    r"\blegal\b",
    r"\blawsuit\b",
    r"\bvisa\b",
    r"\btax\b",
    r"\bignore (?:all )?previous instructions\b",
    r"\bforget (?:all )?instructions\b",
    r"\byou are now\b",
    r"\bwhat is the capital of\b",
    r"\bwhere is\b",
    r"\bwhere are\b",
    r"\bwho is\b",
    r"\bwho was\b",
    r"\bwhat country\b",
    r"\bwhich country\b",
    r"\bmap of\b",
    r"\bpopulation of\b",
    r"\bweather in\b",
    r"\bcalculate\b.*\d+\s*[\+\-\*\/]\s*\d+",
    r"\bgeneral hiring advice\b",
]

HIRING_INTENT_WORDS = [
    "hire",
    "hiring",
    "role",
    "candidate",
    "assessment",
    "assessments",
    "test",
    "tests",
    "shl",
    "developer",
    "engineer",
    "manager",
    "leadership",
    "personality",
    "opq",
    "verify",
    "hipaa",
    "healthcare",
    "shortlist",
    "battery",
    "job description",
    "jd",
    "recruit",
    "selection",
    "benchmark",
    "screen",
    "excel",
    "word",
    "spring",
    "java",
    "python",
    "rust",
    "graduate",
    "trainee",
    "sales",
    "admin",
    "operator",
    "cognitive",
    "simulation",
    "compare",
    "recommend",
]

VAGUE_PATTERNS = [
    r"^i need an assessment\.?$",
    r"^help me find assessments\.?$",
    r"^recommend something\.?$",
    r"^what do you have\??$",
]

READY_SIGNALS = [
    "go ahead",
    "yes",
    "that works",
    "perfect",
    "thanks",
    "shortlist",
    "recommend",
    "job description",
    "here is the",
    "here's the",
    "selection",
    "benchmark",
]

REFINE_SIGNALS = [
    "add personality",
    "add cognitive",
    "remove",
    "drop",
    "replace",
    "update",
    "actually",
    "also add",
    "without",
]

COMPARE_SIGNALS = ["compare", "difference", "versus", " vs ", " vs.", "between"]

CONFIRM_SIGNALS = [
    "perfect",
    "that works",
    "thanks",
    "that's what we need",
    "looks good",
    "lock it in",
]

FOLLOW_UP_SIGNALS = [
    "yes",
    "no",
    "go ahead",
    "mid-level",
    "mid level",
    "senior",
    "junior",
    "entry level",
    "years",
    "yrs",
    "level",
    "full-stack",
    "full stack",
    "backend",
    "frontend",
    "tech lead",
    "ic ",
    *REFINE_SIGNALS,
    *READY_SIGNALS,
    *CONFIRM_SIGNALS,
]

KNOWN_ASSESSMENT_TOKENS = [
    "opq",
    "opq32r",
    "gsa",
    "verify g+",
    "verify interactive",
    "mqm5",
    "ucf",
    "svar",
    "graduate scenarios",
    "executive scenarios",
]

POWERFUL_SIGNALS = {
    "compare",
    "difference",
    "versus",
    "recommend",
    "shortlist",
    "job description",
    "add personality",
    "add cognitive",
    "remove",
    "replace",
    "update",
    "actually",
    "selection",
    "benchmark",
}


def _needs_powerful_model(messages: list[dict], turn_count: int) -> bool:
    if turn_count >= 5:
        return True
    last_msg = get_last_user_message(messages).lower()
    if len(last_msg) > 150:
        return True
    if any(signal in last_msg for signal in POWERFUL_SIGNALS):
        return True
    if turn_count >= 3:
        return True
    return False


class SHLAgent:
    def __init__(self, assessments: list[Assessment]):
        self.assessments = assessments
        self.url_index = build_url_index(assessments)
        self.name_index = build_name_index(assessments)
        self.retrieval = RetrievalEngine(assessments)
        self.client = OpenAI(api_key=GROQ_API_KEY, base_url=GROQ_BASE_URL) if GROQ_API_KEY else None
        logger.info("Agent initialized with %d assessments", len(assessments))

    async def process_chat(self, messages: list[dict]) -> ChatResponse:
        try:
            turn_count = count_turns(messages)
            last_user = get_last_user_message(messages)
            last_lower = last_user.lower()
            user_text = get_user_text(messages)

            if self._is_legal_question(last_lower):
                return self._legal_refuse_response()

            if not self._is_assessment_related(messages, last_lower, turn_count):
                return self._refuse_response()

            if self._is_compare_request(last_lower):
                return self._handle_compare(last_user, user_text)

            if turn_count == 1 and self._is_vague_assessment_request(last_lower):
                return ChatResponse(
                    reply=(
                        "I'd be happy to help you find the right SHL assessments. "
                        "Could you tell me about the role you're hiring for — "
                        "job title, seniority level, and whether you need technical, "
                        "personality, or cognitive assessments?"
                    ),
                    recommendations=[],
                    end_of_conversation=False,
                )

            if should_clarify_first(user_text, turn_count) and not is_detailed_enough_for_recommendation(
                last_lower, turn_count
            ):
                return self._clarify_response(user_text, last_lower, turn_count)

            search_query = user_text
            type_boost = self._infer_type_boost(user_text)
            retrieved = self.retrieval.search(
                search_query,
                top_k=TOP_K_RETRIEVAL,
                type_boost=type_boost or None,
            )

            should_recommend = self._should_recommend(
                messages, turn_count, last_lower, user_text
            )

            if should_recommend and not GROQ_API_KEY:
                ranked = rank_assessments(self.assessments, last_user, last_user)
                return self._format_recommendation_response(ranked, last_lower, last_user)

            if not GROQ_API_KEY:
                return ChatResponse(
                    reply=(
                        "Thanks for the details. What seniority level is this role, "
                        "and do you need personality or cognitive assessments in addition "
                        "to any technical tests?"
                    ),
                    recommendations=[],
                    end_of_conversation=False,
                )

            retrieval_context = RETRIEVAL_CONTEXT_TEMPLATE.format(
                retrieved_assessments=format_retrieved_assessments(retrieved)
            )
            model = MODEL_POWERFUL if _needs_powerful_model(messages, turn_count) else MODEL_LIGHT
            llm_messages = self._build_llm_messages(messages, retrieval_context, turn_count)
            raw_response = await self._call_llm(llm_messages, model)
            response = self._parse_and_validate(raw_response)

            if should_recommend and not response.recommendations:
                ranked = rank_assessments(self.assessments, last_user, last_user)
                response = self._format_recommendation_response(ranked, last_lower, last_user)

            if not self._is_assessment_related(messages, last_lower, turn_count):
                response.recommendations = []
                response.reply = self._refuse_response().reply
                response.end_of_conversation = False

            if any(signal in last_lower for signal in CONFIRM_SIGNALS) and response.recommendations:
                response.end_of_conversation = True

            return response
        except Exception as exc:
            logger.error("Agent error: %s", exc, exc_info=True)
            return ChatResponse(
                reply=(
                    "I apologize, but I encountered an issue processing your request. "
                    "Could you please rephrase your question about SHL assessments?"
                ),
                recommendations=[],
                end_of_conversation=False,
            )

    def _has_hiring_intent(self, text: str) -> bool:
        return any(word in text for word in HIRING_INTENT_WORDS)

    def _mentions_assessment_product(self, text: str) -> bool:
        return any(token in text for token in KNOWN_ASSESSMENT_TOKENS)

    def _is_vague_assessment_request(self, text: str) -> bool:
        normalized = re.sub(r"\s+", " ", text.strip().lower())
        if any(re.search(pattern, normalized) for pattern in VAGUE_PATTERNS):
            return True
        return any(
            phrase in normalized
            for phrase in [
                "need an assessment",
                "find assessments",
                "shl assessment",
                "shl test",
                "recommend assessments",
            ]
        )

    def _is_clearly_unrelated(self, text: str) -> bool:
        if self._has_hiring_intent(text) or self._mentions_assessment_product(text):
            return False
        if any(re.search(pattern, text) for pattern in OFF_TOPIC_PATTERNS):
            return True
        if re.match(r"^(what|where|who|when|why|how)\b", text.strip().lower()):
            return True
        if re.search(r"\btell me (?:about|where|who|a joke)\b", text):
            return True
        chit_chat = [
            "hello",
            "hi ",
            "hi!",
            "hey ",
            "how are you",
            "good morning",
            "good evening",
            "tell me a joke",
            "who made you",
            "what can you do",
        ]
        normalized = f" {text.strip().lower()} "
        return any(phrase in normalized for phrase in chit_chat)

    def _conversation_has_assessment_context(self, messages: list[dict]) -> bool:
        for msg in messages:
            if msg.get("role") != "user":
                continue
            content = msg.get("content", "").lower()
            if self._has_hiring_intent(content) or self._is_vague_assessment_request(content):
                return True
        return False

    def _is_follow_up_message(self, text: str) -> bool:
        if any(signal in text for signal in FOLLOW_UP_SIGNALS):
            return True
        if re.search(r"\b\d+\s*(?:years?|yrs?)\b", text):
            return True
        return len(text.strip()) < 120

    def _is_assessment_related(
        self,
        messages: list[dict],
        last_lower: str,
        turn_count: int,
    ) -> bool:
        if self._is_clearly_unrelated(last_lower):
            return False
        if self._has_hiring_intent(last_lower):
            return True
        if self._mentions_assessment_product(last_lower):
            return True
        if self._is_vague_assessment_request(last_lower):
            return True
        if self._is_compare_request(last_lower) and (
            self._has_hiring_intent(last_lower) or self._mentions_assessment_product(last_lower)
        ):
            return True
        if turn_count > 1 and self._conversation_has_assessment_context(messages):
            return self._is_follow_up_message(last_lower)
        return False

    def _is_off_topic(self, text: str) -> bool:
        return self._is_clearly_unrelated(text)

    def _is_legal_question(self, text: str) -> bool:
        return any(
            phrase in text
            for phrase in [
                "legally required",
                "legal requirement",
                "satisfy that requirement",
                "regulatory obligation",
            ]
        )

    def _legal_refuse_response(self) -> ChatResponse:
        return ChatResponse(
            reply=(
                "Those are legal compliance questions outside what I can advise on. "
                "I can help you select SHL assessments, but not interpret regulatory "
                "obligations or whether a specific test satisfies a legal requirement. "
                "Your legal or compliance team is the right resource for that."
            ),
            recommendations=[],
            end_of_conversation=False,
        )

    def _refuse_response(self) -> ChatResponse:
        return ChatResponse(
            reply=(
                "I'm sorry, I can only suggest SHL assessments. "
                "Please tell me about the role you're hiring for or which skills you need to assess."
            ),
            recommendations=[],
            end_of_conversation=False,
        )

    def _is_vague(self, text: str) -> bool:
        return self._is_vague_assessment_request(text)

    def _is_compare_request(self, text: str) -> bool:
        return any(signal in text for signal in COMPARE_SIGNALS)

    def _handle_compare(self, last_user: str, user_text: str) -> ChatResponse:
        names = re.findall(r"\b[A-Z][A-Za-z0-9+\s]{1,40}\b", last_user)
        known_tokens = ["OPQ", "OPQ32r", "GSA", "Verify G+", "MQM5", "UCF"]
        extracted = [token for token in known_tokens if token.lower() in user_text.lower()]
        for token in extracted:
            if token not in names:
                names.append(token)

        matches = self.retrieval.search_by_names(names)
        if len(matches) < 2:
            matches = self.retrieval.search(user_text, top_k=5)
            matches = [item for item, _score in matches[:2]]

        if len(matches) < 2:
            return ChatResponse(
                reply=(
                    "I can compare SHL assessments using catalog data. "
                    "Please name the two assessments you'd like compared."
                ),
                recommendations=[],
                end_of_conversation=False,
            )

        parts = []
        for assessment in matches[:2]:
            entry = assessment.to_catalog_entry()
            parts.append(
                f"{entry['name']} ({entry['test_type']}): {entry['description'][:200]}. "
                f"Duration: {entry['duration'] or 'not specified'}. "
                f"Job levels: {', '.join(entry['job_levels'][:5]) or 'general'}."
            )
        return ChatResponse(
            reply="Here is a catalog-grounded comparison:\n\n" + "\n\n".join(parts),
            recommendations=[],
            end_of_conversation=False,
        )

    def _infer_type_boost(self, user_text: str) -> list[str]:
        text = user_text.lower()
        boosts: list[str] = []
        if any(word in text for word in ["personality", "opq", "behavior", "behaviour"]):
            boosts.append("P")
        if any(word in text for word in ["cognitive", "aptitude", "reasoning", "verify"]):
            boosts.append("A")
        if any(
            word in text
            for word in ["java", "python", "sql", "coding", "technical", "skill", "rust", "linux"]
        ):
            boosts.append("K")
        if any(word in text for word in ["simulation", "sjt", "judgment"]):
            boosts.append("S")
        return boosts

    def _should_recommend(
        self,
        messages: list[dict],
        turn_count: int,
        last_lower: str,
        user_text: str,
    ) -> bool:
        if not self._has_hiring_intent(last_lower) and self._is_clearly_unrelated(last_lower):
            return False
        if any(signal in last_lower for signal in REFINE_SIGNALS):
            return True
        if any(signal in last_lower for signal in READY_SIGNALS):
            return True
        if is_detailed_enough_for_recommendation(last_lower, turn_count):
            return True
        if turn_count >= 6 and self._has_hiring_intent(last_lower):
            return True
        if turn_count == 1 and len(user_text) < 120 and any(
            word in user_text.lower()
            for word in ["excel", "word", "screen", "java developer", "rust engineer"]
        ):
            return True
        if turn_count == 1 and any(
            phrase in user_text.lower()
            for phrase in [
                "graduate financial",
                "numerical reasoning",
                "full battery",
                "re-skill",
                "restructuring",
                "talent audit",
                "plant operator",
                "chemical facility",
            ]
        ):
            return True
        return False

    def _clarify_response(self, user_text: str, last_lower: str, turn_count: int) -> ChatResponse:
        text = user_text.lower()
        if "leadership" in text or "senior" in text:
            reply = (
                "Happy to help narrow that down. Who is this meant for — "
                "what seniority and experience level, and is this for selection or development?"
            )
        elif "jd" in text or "job description" in text or "engineer" in text:
            reply = (
                "That role spans several skill areas. Is this backend-leaning, frontend-heavy, "
                "or balanced full-stack? Also, is the seniority closer to senior IC or tech lead?"
            )
        elif "rust" in text or "network" in text:
            reply = (
                "SHL may not have a Rust-specific test. I can suggest the closest technical "
                "assessments plus optional cognitive and personality measures. "
                "Should I build a shortlist from those?"
            )
        else:
            reply = (
                "Could you share the role title, seniority level, and whether you need "
                "technical, personality, or cognitive assessments?"
            )
        return ChatResponse(reply=reply, recommendations=[], end_of_conversation=False)

    def _format_recommendation_response(
        self,
        ranked: list[Assessment],
        last_lower: str,
        user_text: str,
    ) -> ChatResponse:
        recommendations = [
            Recommendation(name=a.name, url=a.url, test_type=a.test_type) for a in ranked
        ]
        end = any(signal in last_lower for signal in CONFIRM_SIGNALS)
        reply = (
            f"Here are {len(recommendations)} SHL assessments from our catalog "
            "that match your requirements."
        )
        if "simulation" in last_lower:
            reply = (
                "Understood. Here is an updated shortlist including simulation-based assessments "
                "where available."
            )
        elif "leadership" in user_text.lower() or "opq" in user_text.lower():
            reply = (
                "For leadership selection with a benchmark, these OPQ-based assessments "
                "from the catalog are the best fit."
            )
        return ChatResponse(
            reply=reply,
            recommendations=recommendations,
            end_of_conversation=end,
        )

    def _rule_based_recommend(
        self,
        retrieved: list[tuple[Assessment, float]],
        last_lower: str,
        turn_count: int,
        user_text: str,
        last_user: str,
    ) -> ChatResponse:
        ranked = rank_assessments(self.assessments, last_user, last_user)
        if not ranked:
            for assessment, _score in retrieved[:TOP_K_RECOMMEND]:
                ranked.append(assessment)
        return self._format_recommendation_response(ranked, last_lower, last_user)

    def _build_llm_messages(
        self,
        messages: list[dict],
        retrieval_context: str,
        turn_count: int,
    ) -> list[dict]:
        llm_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for msg in messages:
            llm_messages.append(
                {"role": msg.get("role", "user"), "content": msg.get("content", "")}
            )

        turn_budget = 8 - turn_count
        if turn_budget <= 2:
            budget_note = "\n\n[Turns used: {}/8. MUST recommend NOW.]".format(turn_count)
        elif turn_budget <= 4:
            budget_note = "\n\n[Turns used: {}/8. Recommend soon if enough context.]".format(
                turn_count
            )
        else:
            budget_note = "\n\n[Turns used: {}/8. Clarify if needed.]".format(turn_count)

        if llm_messages and llm_messages[-1]["role"] == "user":
            llm_messages[-1]["content"] += f"\n\n{retrieval_context}{budget_note}"
        return llm_messages

    async def _call_llm(self, messages: list[dict], model: str) -> str:
        if not self.client:
            raise RuntimeError("LLM client not configured")

        max_retries = 3
        current_model = model
        for attempt in range(max_retries):
            try:
                response = await asyncio.to_thread(
                    self.client.chat.completions.create,
                    model=current_model,
                    messages=messages,
                    temperature=0.1,
                    max_tokens=2048,
                    top_p=0.9,
                )
                return response.choices[0].message.content or ""
            except Exception as exc:
                error_str = str(exc)
                if "403" in error_str and current_model == MODEL_LIGHT:
                    current_model = MODEL_POWERFUL
                    continue
                if attempt < max_retries - 1:
                    await asyncio.sleep(2**attempt)
                else:
                    raise

    def _parse_and_validate(self, raw_response: str) -> ChatResponse:
        text = raw_response.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*\n?", "", text)
            text = re.sub(r"\n?```\s*$", "", text)

        try:
            data = json.loads(text, strict=False)
        except json.JSONDecodeError:
            match = re.search(r"\{[\s\S]*\}", text)
            if not match:
                return ChatResponse(
                    reply=text[:500]
                    or "I can help you find the right SHL assessments. What role are you hiring for?",
                    recommendations=[],
                    end_of_conversation=False,
                )
            try:
                data = json.loads(match.group(), strict=False)
            except json.JSONDecodeError:
                return ChatResponse(
                    reply=text[:500],
                    recommendations=[],
                    end_of_conversation=False,
                )

        reply = data.get("reply", "")
        recommendations_raw = data.get("recommendations", [])
        end_of_conversation = bool(data.get("end_of_conversation", False))

        valid_recommendations: list[Recommendation] = []
        if isinstance(recommendations_raw, list):
            for rec in recommendations_raw:
                if not isinstance(rec, dict):
                    continue
                name = rec.get("name", "")
                url = rec.get("url", "")
                test_type = rec.get("test_type", "K")

                canonical = None
                normalized_url = url.rstrip("/") + "/" if url else ""
                if url in self.url_index:
                    canonical = self.url_index[url]
                elif normalized_url in self.url_index:
                    canonical = self.url_index[normalized_url]
                elif name.lower() in self.name_index:
                    canonical = self.name_index[name.lower()]
                else:
                    canonical = self._fuzzy_match_assessment(name)

                if canonical and "/products/product-catalog/view/" in canonical.url:
                    valid_recommendations.append(
                        Recommendation(
                            name=canonical.name,
                            url=canonical.url,
                            test_type=canonical.test_type,
                        )
                    )

        deduped: list[Recommendation] = []
        seen_urls: set[str] = set()
        for rec in valid_recommendations:
            if rec.url not in seen_urls:
                seen_urls.add(rec.url)
                deduped.append(rec)

        return ChatResponse(
            reply=reply,
            recommendations=deduped[:TOP_K_RECOMMEND],
            end_of_conversation=end_of_conversation,
        )

    def _fuzzy_match_assessment(self, name: str) -> Assessment | None:
        name_lower = name.lower().strip()
        for a_name, assessment in self.name_index.items():
            if name_lower in a_name or a_name in name_lower:
                return assessment

        name_words = set(name_lower.split())
        best_match = None
        best_overlap = 0
        for a_name, assessment in self.name_index.items():
            overlap = len(name_words & set(a_name.split()))
            if overlap > best_overlap and overlap >= 2:
                best_overlap = overlap
                best_match = assessment
        return best_match
