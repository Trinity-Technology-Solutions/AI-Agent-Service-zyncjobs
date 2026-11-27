"""Career Switch intent detection and target-role resolution.

Single source of truth for determining whether a Career Coach query:
  - specifies an explicit target role ("confirmed"),
  - is ambiguous between multiple roles ("ambiguous"),
  - asks to switch careers without specifying a target role ("needs_clarification"), or
  - reuses an already-confirmed target role from the current conversation.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

_ENRICHED_SPLIT_RE = re.compile(
    r"\n\n(?:Candidate Profile|Candidate Resume|Recruiter Context):[\s\S]*$",
    re.IGNORECASE,
)
_PREFIX_RE = re.compile(r"^(?:career advice|mentor):\s*", re.IGNORECASE)
_ATTACHMENT_RE = re.compile(r"\n*\[Attached File:[^\]]*\]\s*$", re.IGNORECASE)

_CAREER_SWITCH_RE = re.compile(
    r"\b(?:"
    r"(?:switch|change|pivot|transition|shift)\b[^.!?\n]{0,40}\b(?:career|field|role|domain|track|industry|path)\b"
    r"|(?:career|job|role)\s+(?:switch|change|transition|pivot)"
    r"|(?:new|different|another)\s+(?:career|field)"
    r"|(?:switch|transition|move|pivot|shift)\s+(?:from\s+[^.!?\n]+?\s+)?(?:to|into|towards)\b"
    r"|(?:want|would like|hoping|planning|aiming|looking|trying)\s+to\s+(?:become|be|work as|get into|pursue)\b"
    r"|how\s+(?:can|do|to)\s+(?:i\s+)?become\b"
    r"|suggest\s+a\s+career"
    r"|what\s+career\s+should\s+i"
    r"|which\s+career\b"
    r")",
    re.IGNORECASE,
)

_EXPLICIT_ROLE_PATTERNS = [
    re.compile(
        r"(?:switch|transition|move|pivot|shift|change)\s+(?:my\s+career\s+)?(?:from\s+[^.!?\n]+?\s+)?(?:to|into|towards|as)\s+(?:a|an|the)?\s*([^.!?\n,;]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:want|would like|hoping|planning|aiming|looking|trying)\s+to\s+(?:become|be|work as|get into|pursue)\s+(?:a|an|the)?\s*([^.!?\n,;]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"how\s+(?:can|do|to)\s+(?:i\s+)?become\s+(?:a|an|the)?\s*([^.!?\n,;]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:target\s+role|career\s+goal|aiming\s+for|pursuing|targeting|interested\s+in|go\s+with|choose|pick|select|prefer)\s*(?:is|:|\s+as)?\s*(?:a|an|the)?\s*([^.!?\n,;]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:career|role|job)\s+(?:as|in)\s+(?:a|an|the)?\s*([^.!?\n,;]+)",
        re.IGNORECASE,
    ),
]

_AMBIGUITY_PATTERNS = [
    re.compile(r"\bbetween\s+([^.!?\n,;]+?)\s+and\s+([^.!?\n,;]+)", re.IGNORECASE),
    re.compile(r"\beither\s+([^.!?\n,;]+?)\s+or\s+([^.!?\n,;]+)", re.IGNORECASE),
    re.compile(r"([^.!?\n,;]+?)\s+(?:or|vs\.?|versus)\s+([^.!?\n,;]+)", re.IGNORECASE),
]

_UNCERTAINTY_RE = re.compile(
    r"\b(?:not sure|don'?t know|do not know|unsure|undecided|torn between|can'?t decide|cannot decide|which one|which is better|help me choose|compare)\b",
    re.IGNORECASE,
)

_RESET_ROLE_RE = re.compile(
    r"\b(?:different|another|other|new)\s+(?:career|role|field|direction|option)\b",
    re.IGNORECASE,
)

_NON_SPECIFIC_PHRASES = {
    "career",
    "new career",
    "new career field",
    "career field",
    "new field",
    "another career",
    "another field",
    "different career",
    "different field",
    "different role",
    "new role",
    "new job",
    "another role",
    "something new",
    "something else",
    "anything",
    "anything else",
    "not sure",
    "don't know",
    "do not know",
    "unsure",
    "undecided",
    "whatever",
    "it",
    "that",
    "this",
    "one",
    "either",
    "both",
    "options",
    "suggestions",
    "career transition",
    "career switch",
    "career change",
    "field",
    "role",
    "job",
    "tech",
}

_TRAILING_CLAUSE_RE = re.compile(
    r"\s+(?:instead|please|from\s+.*|with\s+.*|in\s+\d+.*|because\s+.*|since\s+.*|for\s+my\s+.*|as\s+my\s+.*)$",
    re.IGNORECASE,
)
_TRAILING_GENERIC_WORD_RE = re.compile(r"\s+(?:role|position|job|career|field|path|track)$", re.IGNORECASE)
_LEADING_FILLER_RE = re.compile(
    r"^(?:i(?:'d| would)?\s+(?:like|want|prefer)\s+(?:to\s+)?|let(?:'s|s)\s+(?:go with|do|pick|try)\s+|maybe\s+|probably\s+|i think\s+|how about\s+|a\s+|an\s+|the\s+)",
    re.IGNORECASE,
)
_QUESTION_WORD_RE = re.compile(r"\b(?:what|which|where|who|why|how)\b", re.IGNORECASE)

_ASSISTANT_CLARIFICATION_RE = re.compile(
    r"(?:which\s+(?:specific\s+)?(?:target\s+)?(?:role|career|field|direction)|what\s+(?:specific\s+)?(?:target\s+)?(?:role|career|field)|clarify|choose\s+(?:one|a\s+role)|before\s+(?:i\s+)?(?:build|create|generate)\s+a\s+(?:career\s+switch\s+)?plan)",
    re.IGNORECASE,
)


@dataclass
class CareerSwitchResolution:
    status: str  # "confirmed" | "needs_clarification" | "ambiguous" | "not_applicable"
    target_role: Optional[str] = None
    ambiguous_options: list[str] = field(default_factory=list)
    is_career_switch: bool = False


def extract_user_question(query: str) -> str:
    """Strip frontend enrichment wrappers (`career advice:`, `Candidate Profile:`, attachments)."""
    text = _PREFIX_RE.sub("", (query or "").strip())
    text = _ENRICHED_SPLIT_RE.sub("", text)
    text = _ATTACHMENT_RE.sub("", text)
    return text.strip()


def is_career_switch_query(text: str) -> bool:
    """Return True if the user message is asking about switching/changing careers or target roles."""
    return bool(text and _CAREER_SWITCH_RE.search(text))


def _clean_role_candidate(raw: str) -> Optional[str]:
    if not raw:
        return None
    cleaned = raw.strip(" \t\r\n.,!?:;\"'")
    cleaned = _TRAILING_CLAUSE_RE.sub("", cleaned).strip(" \t\r\n.,!?:;\"'")
    for _ in range(2):
        cleaned = _LEADING_FILLER_RE.sub("", cleaned).strip(" \t\r\n.,!?:;\"'")
    cleaned = _TRAILING_GENERIC_WORD_RE.sub("", cleaned).strip(" \t\r\n.,!?:;\"'")

    if not cleaned or len(cleaned) < 2 or len(cleaned) > 80:
        return None
    lowered = cleaned.lower()
    if lowered in _NON_SPECIFIC_PHRASES:
        return None
    if _QUESTION_WORD_RE.search(lowered):
        return None
    if len(cleaned.split()) > 6:
        return None
    return cleaned


def _extract_ambiguous_options(text: str) -> list[str]:
    for pat in _AMBIGUITY_PATTERNS:
        m = pat.search(text)
        if m:
            left = _clean_role_candidate(m.group(1))
            right = _clean_role_candidate(m.group(2))
            if left and right and left.lower() != right.lower():
                return [left, right]
    return []


def extract_explicit_target_role(
    text: str, *, allow_bare_role: bool = False
) -> tuple[Optional[str], list[str]]:
    """Extract an explicit target role or ambiguous options from a single user message.

    Returns (target_role, ambiguous_options).
    """
    if not text:
        return None, []

    ambiguous_options = _extract_ambiguous_options(text)
    if ambiguous_options:
        return None, ambiguous_options

    if _UNCERTAINTY_RE.search(text):
        return None, []

    for pat in _EXPLICIT_ROLE_PATTERNS:
        m = pat.search(text)
        if m:
            candidate = _clean_role_candidate(m.group(1))
            if candidate:
                return candidate, []

    if allow_bare_role and not is_career_switch_query(text):
        # Short direct reply to a clarification prompt (e.g. "Data Analyst", "DevOps Engineer")
        if "?" not in text:
            candidate = _clean_role_candidate(text)
            if candidate:
                return candidate, []

    return None, []


def _assistant_asked_for_clarification(content: str) -> bool:
    return bool(content and _ASSISTANT_CLARIFICATION_RE.search(content))


def resolve_career_switch_state(
    clean_query: str,
    history: Optional[list[dict]] = None,
    prefs: Optional[dict] = None,
) -> CareerSwitchResolution:
    """Resolve the target-role state across the current query and conversation history.

    Never promotes profile skills, current job title, or stale profile target_role
    into a confirmed Career Switch target role when the user has not specified one.
    """
    question = extract_user_question(clean_query)
    history = history or []
    prefs = prefs or {}

    # 1. Replay conversation history in chronological order to recover any
    #    previously confirmed target role in THIS conversation.
    conv_target_role: Optional[str] = None
    prev_assistant_clarified = False
    conv_has_career_switch = False

    for turn in history:
        role = str(turn.get("role", "")).lower()
        content = extract_user_question(str(turn.get("content", "")))
        if role == "assistant":
            prev_assistant_clarified = _assistant_asked_for_clarification(content)
            continue
        if role == "user":
            if is_career_switch_query(content):
                conv_has_career_switch = True
            explicit, amb = extract_explicit_target_role(
                content, allow_bare_role=prev_assistant_clarified
            )
            if amb or _UNCERTAINTY_RE.search(content):
                conv_target_role = None
            elif explicit:
                conv_target_role = explicit
            elif is_career_switch_query(content) and _RESET_ROLE_RE.search(content) and not explicit:
                conv_target_role = None
            prev_assistant_clarified = False

    # Also honour explicit conversation-level confirmed_target_role passed by frontend
    # if history didn't already supersede or reset it.
    prefs_confirmed = prefs.get("confirmed_target_role")
    if not conv_target_role and isinstance(prefs_confirmed, str) and prefs_confirmed.strip():
        conv_target_role = prefs_confirmed.strip()

    # Check if the latest assistant message (right before this user turn) asked for clarification.
    last_assistant_clarified = False
    for turn in reversed(history):
        if str(turn.get("role", "")).lower() == "assistant":
            last_assistant_clarified = _assistant_asked_for_clarification(
                str(turn.get("content", ""))
            )
            break

    # 2. Evaluate the current user query.
    current_is_switch = is_career_switch_query(question)
    explicit_now, ambiguous_now = extract_explicit_target_role(
        question, allow_bare_role=last_assistant_clarified
    )

    if ambiguous_now:
        return CareerSwitchResolution(
            status="ambiguous",
            target_role=None,
            ambiguous_options=ambiguous_now,
            is_career_switch=True,
        )

    if explicit_now:
        return CareerSwitchResolution(
            status="confirmed",
            target_role=explicit_now,
            is_career_switch=True,
        )

    if current_is_switch or last_assistant_clarified or conv_has_career_switch:
        if _UNCERTAINTY_RE.search(question):
            return CareerSwitchResolution(
                status="needs_clarification",
                target_role=None,
                is_career_switch=True,
            )
        if conv_target_role and not (current_is_switch and _RESET_ROLE_RE.search(question)):
            return CareerSwitchResolution(
                status="confirmed",
                target_role=conv_target_role,
                is_career_switch=True,
            )
        if current_is_switch or last_assistant_clarified:
            return CareerSwitchResolution(
                status="needs_clarification",
                target_role=None,
                is_career_switch=True,
            )

    return CareerSwitchResolution(
        status="not_applicable",
        target_role=conv_target_role,
        is_career_switch=False,
    )


_PREMATURE_PLAN_RE = re.compile(
    r"(?:\bphase\s*1\b|\bstep\s*1\b|\bmonth\s*1\b|0[-–]3\s*months|career\s*roadmap\s*:)",
    re.IGNORECASE,
)


def ensure_clarification_response(
    reply: str,
    *,
    status: str,
    current_role: str = "",
    skills: Optional[list[str]] = None,
    ambiguous_options: Optional[list[str]] = None,
) -> str:
    """Guarantee that a clarification/ambiguous response asks the user to choose a target role
    and never returns an unconfirmed career-switch plan/roadmap."""
    cleaned = (reply or "").strip()
    if (
        cleaned
        and "?" in cleaned
        and not _PREMATURE_PLAN_RE.search(cleaned)
    ):
        return cleaned

    skills = [s for s in (skills or []) if isinstance(s, str) and s.strip()]
    profile_note = ""
    if current_role and skills:
        profile_note = (
            f"Based on your profile as a **{current_role}** with skills in "
            f"**{', '.join(skills[:5])}**, I can tailor a step-by-step transition plan once you pick a direction.\n\n"
        )
    elif current_role:
        profile_note = (
            f"Based on your current role as a **{current_role}**, I can tailor a transition plan once you pick a direction.\n\n"
        )
    elif skills:
        profile_note = (
            f"With your background in **{', '.join(skills[:5])}**, I can tailor a transition plan once you pick a direction.\n\n"
        )

    if status == "ambiguous" and ambiguous_options:
        opts = " or ".join(f"**{opt}**" for opt in ambiguous_options)
        return (
            f"{profile_note}"
            f"You mentioned {opts}. Which specific target role would you like to focus on first? "
            f"Once you confirm your choice, I'll build your personalized career switch plan."
        )

    return (
        f"{profile_note}"
        "Which specific target role or career field would you like to switch to? "
        "Please share the role you want to pursue (or a few options you're considering), "
        "and I'll build a tailored transition plan for it."
    )
