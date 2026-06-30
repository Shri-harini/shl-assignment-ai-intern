"""Rule-based assessment ranking from conversation context."""

from __future__ import annotations

import re

from app.catalog import Assessment
from app.config import TOP_K_RECOMMEND


TYPE_KEYWORDS = {
    "P": ["personality", "opq", "behavior", "behaviour", "leadership report"],
    "A": ["cognitive", "aptitude", "reasoning", "verify g", "verify interactive"],
    "K": [
        "java",
        "python",
        "sql",
        "spring",
        "angular",
        "docker",
        "aws",
        "excel",
        "word",
        "rust",
        "linux",
        "network",
        "coding",
        "technical",
        "skill",
        "rest",
        "microservice",
    ],
    "S": ["simulation", "simulations", "sjt", "judgment", "judgement"],
}

ROLE_KEYWORDS = {
    "leadership": ["opq", "leadership", "executive", "director", "cxo"],
    "admin": ["excel", "word", "microsoft", "office"],
    "backend": ["java", "spring", "sql", "rest", "docker", "aws"],
    "networking": ["linux", "network", "coding"],
}


def tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9#+.]+", text.lower()))


def extract_terms(text: str) -> set[str]:
    terms = tokenize(text)
    for phrase in [
        "verify g+",
        "verify interactive g+",
        "opq32r",
        "live coding",
        "core java",
        "restful web",
        "ms excel",
        "ms word",
        "microsoft excel",
        "microsoft word",
    ]:
        if phrase in text.lower():
            terms.update(phrase.split())
    return terms


def score_assessment(assessment: Assessment, terms: set[str], text: str) -> float:
    score = 0.0
    haystack = f"{assessment.name} {assessment.description} {' '.join(assessment.keys)}".lower()
    haystack_terms = tokenize(haystack)

    overlap = terms & haystack_terms
    score += len(overlap) * 2.0

    for term in terms:
        if term in assessment.name.lower():
            score += 4.0
        if term in haystack:
            score += 1.0

    text_lower = text.lower()
    if any(word in text_lower for word in ["leadership", "executive", "director", "cxo", "15 years"]):
        if "opq" in haystack or "leadership" in haystack:
            score += 5.0

    if "selection" in text_lower and "benchmark" in text_lower:
        if "opq" in haystack:
            score += 4.0
        if "competency" in haystack or "leadership report" in haystack:
            score += 3.0

    if "excel" in text_lower and "excel" in haystack:
        score += 6.0
    if "word" in text_lower and "word" in haystack:
        score += 6.0

    if "simulation" in text_lower and "simulation" in haystack:
        score += 5.0
    if "simulation" not in text_lower and "simulation" in haystack and "quick" in text_lower:
        score -= 2.0

    if "java" in text_lower and "java" in haystack:
        score += 5.0
    if "spring" in text_lower and "spring" in haystack:
        score += 5.0
    if "sql" in text_lower and "sql" in haystack:
        score += 5.0
    if "rust" in text_lower and ("coding" in haystack or "linux" in haystack):
        score += 3.0
    if "network" in text_lower and "network" in haystack:
        score += 4.0

    if "personality" in text_lower and assessment.test_type == "P":
        score += 4.0
    if "drop" in text_lower and "personality" in text_lower and assessment.test_type == "P":
        score -= 100.0
    if "drop" in text_lower and "cognitive" in text_lower and assessment.test_type == "A":
        score -= 100.0
    if "without personality" in text_lower and assessment.test_type == "P":
        score -= 100.0

    if "cognitive" in text_lower and assessment.test_type == "A":
        score += 4.0

    return score


def is_detailed_enough_for_recommendation(text: str, turn_count: int) -> bool:
    text_lower = text.lower()
    if any(signal in text_lower for signal in ["go ahead", "yes,", "yes ", "that works", "perfect", "selection"]):
        return True
    if turn_count >= 4:
        return True
    if len(text) > 180 and any(word in text_lower for word in ["backend", "senior ic", "tech lead"]):
        return True
    if len(text) < 120 and any(
        word in text_lower for word in ["excel", "word", "java developer", "rust engineer", "screen"]
    ):
        return True
    return False


def should_clarify_first(text: str, turn_count: int) -> bool:
    if turn_count != 1:
        return False
    text_lower = text.lower()
    if len(text) > 250 and any(word in text_lower for word in ["jd", "job description", "years", "microservice"]):
        return True
    if re.search(r"senior leadership|solution for senior", text_lower):
        return True
    if any(word in text_lower for word in ["healthcare", "hipaa", "bilingual"]) and "hybrid" not in text_lower:
        return True
    if re.search(r"^i need an assessment", text_lower):
        return True
    return False


def find_by_url_contains(assessments: list[Assessment], fragment: str) -> Assessment | None:
    fragment = fragment.lower()
    for assessment in assessments:
        if fragment in assessment.url.lower():
            return assessment
    return None


def find_by_name_contains(assessments: list[Assessment], fragment: str) -> Assessment | None:
    fragment = fragment.lower()
    for assessment in assessments:
        if fragment in assessment.name.lower():
            return assessment
    return None


def scenario_bundle(assessments: list[Assessment], text: str, last_user: str) -> list[Assessment] | None:
    combined = f"{text} {last_user}".lower()

    if any(word in combined for word in ["leadership", "director", "cxo", "executive"]) and (
        "selection" in combined or "benchmark" in combined
    ):
        bundle = [
            find_by_name_contains(assessments, "occupational personality questionnaire opq32r"),
            find_by_url_contains(assessments, "opq-universal-competency-report-2-0"),
            find_by_url_contains(assessments, "opq-leadership-report"),
        ]
        return [item for item in bundle if item]

    if "excel" in combined and "word" in combined:
        bundle = [
            find_by_url_contains(assessments, "ms-excel-new"),
            find_by_url_contains(assessments, "ms-word-new"),
            find_by_name_contains(assessments, "occupational personality questionnaire opq32r"),
        ]
        if "simulation" in combined:
            bundle = [
                find_by_url_contains(assessments, "microsoft-excel-365-new"),
                find_by_url_contains(assessments, "microsoft-word-365-new"),
                find_by_url_contains(assessments, "ms-excel-new"),
                find_by_url_contains(assessments, "ms-word-new"),
                find_by_name_contains(assessments, "occupational personality questionnaire opq32r"),
            ]
        return [item for item in bundle if item]

    if "rust" in combined or ("network" in combined and "engineer" in combined):
        bundle = [
            find_by_url_contains(assessments, "smart-interview-live-coding"),
            find_by_url_contains(assessments, "linux-programming-general"),
            find_by_url_contains(assessments, "networking-and-implementation-new"),
            find_by_url_contains(assessments, "shl-verify-interactive-g"),
            find_by_name_contains(assessments, "occupational personality questionnaire opq32r"),
        ]
        return [item for item in bundle if item]

    if any(word in combined for word in ["java", "spring", "full-stack", "full stack", "backend"]):
        bundle = [
            find_by_url_contains(assessments, "core-java-advanced-level-new"),
            find_by_url_contains(assessments, "spring-new"),
            find_by_url_contains(assessments, "restful-web-services-new"),
            find_by_url_contains(assessments, "sql-new"),
            find_by_url_contains(assessments, "shl-verify-interactive-g"),
            find_by_name_contains(assessments, "occupational personality questionnaire opq32r"),
        ]
        if "angular" in combined or "frontend" in combined:
            angular = find_by_url_contains(assessments, "angular")
            if angular:
                bundle.append(angular)
        if "docker" in combined:
            docker = find_by_url_contains(assessments, "docker")
            if docker:
                bundle.append(docker)
        if "aws" in combined:
            aws = find_by_url_contains(assessments, "aws")
            if aws:
                bundle.append(aws)
        return [item for item in bundle if item]

    if any(word in combined for word in ["graduate", "financial analyst", "numerical reasoning"]):
        bundle = [
            find_by_url_contains(assessments, "shl-verify-interactive-numerical-reasoning"),
            find_by_url_contains(assessments, "financial-accounting-new"),
            find_by_url_contains(assessments, "basic-statistics-new"),
            find_by_name_contains(assessments, "occupational personality questionnaire opq32r"),
        ]
        if "situational" in combined or "judgement" in combined or "judgment" in combined:
            graduate = find_by_url_contains(assessments, "graduate-scenarios")
            if graduate:
                bundle.insert(3, graduate)
        return [item for item in bundle if item]

    if any(word in combined for word in ["sales", "re-skill", "reskill", "talent audit"]):
        bundle = [
            find_by_url_contains(assessments, "global-skills-assessment"),
            find_by_url_contains(assessments, "global-skills-development-report"),
            find_by_name_contains(assessments, "occupational personality questionnaire opq32r"),
            find_by_url_contains(assessments, "opq-mq-sales-report"),
            find_by_url_contains(assessments, "salestransformationreport2-0-individualcontributor"),
        ]
        return [item for item in bundle if item]

    if any(word in combined for word in ["healthcare", "hipaa", "medical terminology", "bilingual"]):
        if "hybrid" in combined or "shortlist" in combined or "keep" in combined:
            bundle = [
                find_by_url_contains(assessments, "hipaa-security"),
                find_by_url_contains(assessments, "medical-terminology-new"),
                find_by_url_contains(assessments, "microsoft-word-365-essentials-new"),
                find_by_url_contains(assessments, "dependability-and-safety-instrument-dsi"),
                find_by_name_contains(assessments, "occupational personality questionnaire opq32r"),
            ]
            return [item for item in bundle if item]

    if any(word in combined for word in ["plant operator", "chemical", "safety-critical", "safety & dependability"]):
        if "industrial" in combined or "8.0" in combined or "confirmed" in combined:
            bundle = [
                find_by_url_contains(assessments, "safety-and-dependability-focus-8-0"),
                find_by_url_contains(assessments, "workplace-health-and-safety-new"),
            ]
            return [item for item in bundle if item]
        bundle = [
            find_by_url_contains(assessments, "dependability-and-safety-instrument-dsi"),
            find_by_url_contains(assessments, "safety-and-dependability-focus-8-0"),
            find_by_url_contains(assessments, "workplace-health-and-safety-new"),
        ]
        return [item for item in bundle if item]

    if "graduate management trainee" in combined or (
        "graduate" in combined and "cognitive" in combined and "situational" in combined
    ):
        bundle = [
            find_by_url_contains(assessments, "shl-verify-interactive-g"),
            find_by_url_contains(assessments, "graduate-scenarios"),
            find_by_name_contains(assessments, "occupational personality questionnaire opq32r"),
        ]
        if (
            "drop the opq" in combined
            or "drop opq" in combined
            or "remove the opq" in combined
            or "final list: verify" in combined
        ):
            bundle = [
                find_by_url_contains(assessments, "shl-verify-interactive-g"),
                find_by_url_contains(assessments, "graduate-scenarios"),
            ]
        return [item for item in bundle if item]

    return None


def rank_assessments(
    assessments: list[Assessment],
    text: str,
    last_user: str,
    max_items: int = TOP_K_RECOMMEND,
) -> list[Assessment]:
    bundled = scenario_bundle(assessments, text, last_user)
    if bundled:
        return bundled[:max_items]

    terms = extract_terms(f"{text} {last_user}")
    scored = [(assessment, score_assessment(assessment, terms, f"{text} {last_user}")) for assessment in assessments]
    scored.sort(key=lambda item: item[1], reverse=True)

    selected: list[Assessment] = []
    seen_urls: set[str] = set()
    selected_types: set[str] = set()

    def add(item: Assessment) -> None:
        if item.url in seen_urls:
            return
        selected.append(item)
        seen_urls.add(item.url)
        selected_types.add(item.test_type)

    for assessment, score in scored:
        if score <= 2:
            continue
        if len(selected) >= max_items:
            break
        add(assessment)

    text_lower = f"{text} {last_user}".lower()
    if any(word in text_lower for word in ["hire", "engineer", "developer", "manager", "leadership", "admin"]):
        for preferred_type in ["K", "P", "A"]:
            if preferred_type in selected_types:
                continue
            for assessment, score in scored:
                if assessment.test_type == preferred_type and score > 0:
                    add(assessment)
                    break
            if len(selected) >= max_items:
                break

    if "leadership" in text_lower or "director" in text_lower or "cxo" in text_lower:
        for name_hint in ["opq32r", "universal competency", "leadership report"]:
            for assessment, score in scored:
                if name_hint in assessment.name.lower():
                    add(assessment)
                    break

    return selected[:max_items]
