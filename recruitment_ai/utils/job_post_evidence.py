"""Source-backed fields used by both JD parser paths."""

import re
from decimal import Decimal, InvalidOperation


_AMOUNT = r"(?P<{prefix}_currency>INR|USD|AED|OMR|QAR|SAR|KWD|EUR|GBP|\u20b9|\$|\u20ac|\u00a3)?\s*(?P<{prefix}_number>\d[\d,]*(?:\.\d+)?)\s*(?P<{prefix}_unit>lpa|lakhs?|lacs?|crores?|cr|k)?\b"
_SALARY = re.compile(
    r"^(?P<bound>up\s*to|upto|maximum(?:\s+of)?|from|starting(?:\s+at)?|minimum(?:\s+of)?)?\s*"
    + _AMOUNT.format(prefix="first")
    + r"(?:\s*(?:[-\u2013\u2014]|\bto\b)\s*" + _AMOUNT.format(prefix="second") + r")?"
    + r"\s*(?P<rate>per\s+(?:annum|year|month|hour)|annually|yearly|monthly|hourly|/\s*(?:yr|mo|hr))?"
    + r"\s*(?:\([^()]*\))?\s*\.?$",
    re.I,
)
_SALARY_LABEL = re.compile(r"^(?:fixed\s+)?(?:salary(?:\s+(?:range|package))?|pay|compensation|ctc)\s*[:\u2013\u2014-]\s*(.+)$", re.I)
_CURRENCIES = {"\u20b9": "INR", "$": "USD", "\u20ac": "EUR", "\u00a3": "GBP"}
_LABELS = {
    "company": re.compile(r"^(?:company(?: name)?|employer)\s*:\s*(.{2,100})$", re.I),
    "jobTitle": re.compile(r"^(?:job title|position|role)\s*:\s*(.{2,80})$", re.I),
    "location": re.compile(r"^(?:job location|location|work location)\s*:\s*(.{2,100})$", re.I),
}
_SECTIONS = {
    "responsibilities": re.compile(r"^(?:key |job )?(?:responsibilities|duties)$", re.I),
    "requirements": re.compile(r"^(?:required skills(?: and qualifications)?|required qualifications|requirements|qualifications|eligibility)$", re.I),
    "preferred": re.compile(r"^(?:preferred(?: skills| qualifications)?|nice to have|good to have|optional skills)$", re.I),
    "other": re.compile(r"^(?:about .+|job overview|what we offer|benefits|how to apply)$", re.I),
}
_NOT_SKILL = re.compile(r"\b(?:freshers?|fresh graduates?|academic projects?|internships?|years? of experience|degree|mba|salary|apply|citizenship|visa sponsorship)\b", re.I)


def _plain_lines(text):
    return [re.sub(r"^\s*#{1,6}\s*|\*\*|^\s*[-*\u2022]\s+", "", line).strip()
            for line in text.splitlines()]


def _currency(value):
    return _CURRENCIES.get(value or "", (value or "").upper())


def _salary(text):
    for line in _plain_lines(text):
        label = _SALARY_LABEL.fullmatch(line)
        if not label:
            continue
        match = _SALARY.fullmatch(label.group(1))
        if not match:
            continue
        data = match.groupdict()
        explicit_first_unit = (data["first_unit"] or "").lower()
        explicit_second_unit = (data["second_unit"] or "").lower()
        first_unit = explicit_first_unit
        last_unit = explicit_second_unit

        def amount(number, unit):
            scale = 10_000_000 if unit.startswith("cr") else 1_000 if unit == "k" else 100_000 if unit else 1
            return int(Decimal(number.replace(",", "")) * scale)

        try:
            if data["second_number"]:
                if not first_unit and Decimal(data["first_number"].replace(",", "")) < 1000:
                    first_unit = explicit_second_unit
                if not last_unit and Decimal(data["second_number"].replace(",", "")) < 1000:
                    last_unit = explicit_first_unit
            first = amount(data["first_number"], first_unit)
            second = amount(data["second_number"], last_unit) if data["second_number"] else first
        except (InvalidOperation, OverflowError, ValueError):
            continue
        if not 0 < first <= second <= 999_999_999_999:
            continue
        first_currency = _currency(data["first_currency"])
        second_currency = _currency(data["second_currency"])
        if first_currency and second_currency and first_currency != second_currency:
            continue
        currency = first_currency or second_currency or ("INR" if first_unit not in ("", "k") else "")
        raw_rate = (data["rate"] or "").lower()
        rate = "per month" if "month" in raw_rate or raw_rate.endswith("mo") else (
            "per hour" if "hour" in raw_rate or raw_rate.endswith("hr") else "per year"
        )
        bound = (data["bound"] or "").lower()
        if data["second_number"]:
            kind = "Range"
        elif bound.startswith(("up", "maximum")):
            kind, first = "Maximum amount", 0
        elif bound:
            kind, second = "Starting amount", 0
        else:
            kind = "Exact amount"
        result = {"salaryMin": first, "salaryMax": second, "payRate": rate, "payType": kind}
        if currency:
            result["currency"] = currency
        return result
    return {}


def _skill_key(value):
    return re.sub(r"[^\w+#]+", " ", value.lower()).strip()


def apply_job_evidence(parsed, text):
    result = dict(parsed)
    lines = _plain_lines(text)
    sections = {key: [] for key in _SECTIONS}
    general = []
    active = None
    for line in lines:
        if not line:
            continue
        for field, pattern in _LABELS.items():
            match = pattern.fullmatch(line)
            if match:
                result[field] = match.group(1).strip()
        heading = line.rstrip(":").strip().replace("&", "and")
        section = next((key for key, pattern in _SECTIONS.items() if pattern.fullmatch(heading)), None)
        if section:
            active = section
        elif active:
            sections[active].append(line)
        else:
            general.append(line)

    for field in ("responsibilities", "requirements"):
        if sections[field]:
            result[field] = sections[field][:8]

    for field, source in (
        ("mustHaveSkills", general + sections["requirements"] + sections["responsibilities"]),
        ("goodToHaveSkills", sections["preferred"]),
    ):
        # Optional skills written inline are allowed when the line explicitly says they are a plus.
        if field == "goodToHaveSkills":
            source = source + [line for line in lines if re.search(r"\b(?:nice to have|is a plus|added advantage)\b", line, re.I)]
        source_text = " " + _skill_key(" ".join(source)) + " "
        seen = set()
        result[field] = [
            skill.strip() for skill in result.get(field, [])
            if isinstance(skill, str) and len(skill.strip()) <= 45
            and not _NOT_SKILL.search(skill)
            and (key := _skill_key(skill)) and f" {key} " in source_text
            and not (key in seen or seen.add(key))
        ]

    if re.search(r"\bM\.?B\.?A\b|\bmaster of business administration\b", " ".join(general + sections["requirements"]), re.I):
        result["educationLevel"] = "Master's Degree"
    if re.search(r"\bfreshers?\b|\bfresh graduates?\b|\bno (?:prior )?experience required\b", text, re.I):
        result["experienceLevel"] = "Entry"
        if not result.get("experienceRange"):
            result["experienceRange"] = "0-1 years"
    # Send the current source verbatim, even if the model paraphrases or omits it.
    result["description"] = text
    result.update({"salaryMin": 0, "salaryMax": 0, "payRate": "", "payType": ""})
    result.update(_salary(text))
    return result
