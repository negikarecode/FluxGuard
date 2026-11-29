import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class ScrubMatch:
    start: int
    end: int
    placeholder: str
    category: str
    is_secret: bool


@dataclass(slots=True)
class ScrubResult:
    redacted_count: int = 0
    secret_count: int = 0
    pii_count: int = 0
    categories: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class _PatternRule:
    pattern: re.Pattern[str]
    placeholder: str
    category: str
    is_secret: bool


AWS_ACCESS_KEY_PATTERN: re.Pattern[str] = re.compile(
    r"\b(?:A3T[A-Z0-9]|AKIA|AGPA|AIDA|AROA|AIPA|ANPA|ANVA|ASIA)[A-Z0-9]{16}\b"
)
BEARER_TOKEN_PATTERN: re.Pattern[str] = re.compile(
    r"\bBearer\s+[A-Za-z0-9\-._~+/]{16,}=*(?=\s|$|[,;\"'\)\]])"
)
JWT_PATTERN: re.Pattern[str] = re.compile(
    r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"
)
AADHAAR_PATTERN: re.Pattern[str] = re.compile(
    r"(?<!\d)[2-9][0-9]{3}(?:[\s-]?[0-9]{4}){2}(?!\d)"
)
PAN_PATTERN: re.Pattern[str] = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
EMAIL_PATTERN: re.Pattern[str] = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)
PHONE_PATTERN: re.Pattern[str] = re.compile(
    r"(?<![A-Za-z0-9._-])(?:"
    r"\+[1-9]\d{0,2}(?:[-.\s]?\(?\d{2,5}\)?){2,4}"
    r"|(?:\(\d{3}\)[-.\s]?|\d{3}[-.\s])\d{3}[-.\s]\d{4}"
    r"|[6-9]\d{4}[-.\s]?\d{5}"
    r")(?!\d)"
)
HIGH_ENTROPY_CANDIDATE_PATTERN: re.Pattern[str] = re.compile(
    r"(?<![A-Za-z0-9_-])[A-Za-z0-9][A-Za-z0-9_-]{19,}[A-Za-z0-9](?![A-Za-z0-9_-])"
)
ALPHANUMERIC_SEGMENT_PATTERN: re.Pattern[str] = re.compile(r"[A-Za-z0-9]+")

ORDERED_RULES: tuple[_PatternRule, ...] = (
    _PatternRule(AWS_ACCESS_KEY_PATTERN, "<REDACTED_AWS_KEY>", "aws_access_key", True),
    _PatternRule(BEARER_TOKEN_PATTERN, "<REDACTED_BEARER_TOKEN>", "bearer_token", True),
    _PatternRule(JWT_PATTERN, "<REDACTED_JWT>", "jwt", True),
    _PatternRule(AADHAAR_PATTERN, "<REDACTED_AADHAAR>", "aadhaar", False),
    _PatternRule(PAN_PATTERN, "<REDACTED_PAN>", "pan", False),
    _PatternRule(EMAIL_PATTERN, "<REDACTED_EMAIL>", "email", False),
    _PatternRule(PHONE_PATTERN, "<REDACTED_PHONE>", "phone", False),
)

ENTROPY_THRESHOLD: float = 4.5
MIN_HIGH_ENTROPY_LENGTH: int = 20


def shannon_entropy(value: str) -> float:
    length = len(value)
    if length == 0:
        return 0.0
    counts = Counter(value)
    return -sum((count / length) * math.log2(count / length) for count in counts.values())


def _is_high_entropy_api_key(candidate: str) -> bool:
    if len(candidate) <= MIN_HIGH_ENTROPY_LENGTH:
        return False
    if shannon_entropy(candidate) > ENTROPY_THRESHOLD:
        return True
    for segment in ALPHANUMERIC_SEGMENT_PATTERN.findall(candidate):
        if len(segment) > MIN_HIGH_ENTROPY_LENGTH and shannon_entropy(segment) > ENTROPY_THRESHOLD:
            return True
    return False


def _overlaps_existing(start: int, end: int, claimed: list[ScrubMatch]) -> bool:
    for item in claimed:
        if start < item.end and end > item.start:
            return True
    return False


def _collect_matches(text: str) -> list[ScrubMatch]:
    matches: list[ScrubMatch] = []

    for rule in ORDERED_RULES:
        for match in rule.pattern.finditer(text):
            start, end = match.span()
            if rule.category == "phone":
                digit_count = sum(1 for ch in match.group(0) if ch.isdigit())
                if digit_count < 10 or digit_count > 15:
                    continue
            if _overlaps_existing(start, end, matches):
                continue
            matches.append(
                ScrubMatch(
                    start=start,
                    end=end,
                    placeholder=rule.placeholder,
                    category=rule.category,
                    is_secret=rule.is_secret,
                )
            )

    for match in HIGH_ENTROPY_CANDIDATE_PATTERN.finditer(text):
        start, end = match.span()
        if _overlaps_existing(start, end, matches):
            continue
        candidate = match.group(0)
        if _is_high_entropy_api_key(candidate):
            matches.append(
                ScrubMatch(
                    start=start,
                    end=end,
                    placeholder="<REDACTED_API_KEY>",
                    category="high_entropy_api_key",
                    is_secret=True,
                )
            )

    matches.sort(key=lambda item: item.start)
    return matches


def scrub_text(text: str) -> tuple[str, ScrubResult]:
    if not text:
        return text, ScrubResult()
    matches = _collect_matches(text)
    if not matches:
        return text, ScrubResult()

    parts: list[str] = []
    cursor = 0
    result = ScrubResult()
    for item in matches:
        parts.append(text[cursor : item.start])
        parts.append(item.placeholder)
        cursor = item.end
        result.redacted_count += 1
        if item.is_secret:
            result.secret_count += 1
        else:
            result.pii_count += 1
        result.categories.append(item.category)
    parts.append(text[cursor:])
    return "".join(parts), result


def _merge_results(target: ScrubResult, source: ScrubResult) -> None:
    target.redacted_count += source.redacted_count
    target.secret_count += source.secret_count
    target.pii_count += source.pii_count
    target.categories.extend(source.categories)


def scrub_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], ScrubResult]:
    total_result = ScrubResult()
    scrubbed_messages: list[dict[str, Any]] = []

    for message in messages:
        if not isinstance(message, dict):
            scrubbed_messages.append(message)
            continue

        content = message.get("content")
        if isinstance(content, str):
            new_content, item_result = scrub_text(content)
            _merge_results(total_result, item_result)
            if item_result.redacted_count > 0:
                updated = dict(message)
                updated["content"] = new_content
                scrubbed_messages.append(updated)
            else:
                scrubbed_messages.append(message)
            continue

        if isinstance(content, list):
            new_parts: list[dict[str, Any]] = []
            modified = False
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    raw_text = part.get("text")
                    if isinstance(raw_text, str):
                        new_text, item_result = scrub_text(raw_text)
                        _merge_results(total_result, item_result)
                        if item_result.redacted_count > 0:
                            modified = True
                            updated_part = dict(part)
                            updated_part["text"] = new_text
                            new_parts.append(updated_part)
                            continue
                new_parts.append(part)

            if modified:
                updated = dict(message)
                updated["content"] = new_parts
                scrubbed_messages.append(updated)
            else:
                scrubbed_messages.append(message)
            continue

        scrubbed_messages.append(message)

    return scrubbed_messages, total_result
