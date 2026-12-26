"""Answer scoring utilities for RLM task evaluation."""

from __future__ import annotations

import re
import unicodedata
from datetime import UTC, datetime
from typing import Any

_PAIR_PATTERN = re.compile(r"\(\s*([^,\s()]+)\s*,\s*([^,\s()]+)\s*\)")


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _extract_first_number(text: str) -> float | None:
    match = re.search(r"[-+]?\d+(?:\.\d+)?", text or "")
    if match is None:
        return None
    try:
        return float(match.group(0))
    except Exception:
        return None


def _normalize_pair(a: str, b: str) -> tuple[str, str]:
    first, second = sorted((_normalize_text(a), _normalize_text(b)))
    return first, second


def _parse_expected_pairs(values: Any) -> set[tuple[str, str]] | None:
    if not isinstance(values, list):
        return None
    parsed: set[tuple[str, str]] = set()
    for item in values:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            parsed.add(_normalize_pair(str(item[0]), str(item[1])))
            continue
        if isinstance(item, str) and "," in item:
            left, right = item.split(",", 1)
            parsed.add(_normalize_pair(left, right))
            continue
        return None
    return parsed


def _parse_observed_pairs(answer_text: str) -> set[tuple[str, str]]:
    parsed: set[tuple[str, str]] = set()
    for match in _PAIR_PATTERN.finditer(answer_text):
        parsed.add(_normalize_pair(match.group(1), match.group(2)))
    if parsed:
        return parsed

    for raw_line in answer_text.splitlines():
        line = raw_line.strip().strip("()")
        if not line or "," not in line:
            continue
        left, right = line.split(",", 1)
        parsed.add(_normalize_pair(left, right))
    return parsed


def _one_of_values(expected: dict[str, Any]) -> list[Any] | None:
    values = expected.get("values")
    if isinstance(values, list):
        return values
    options = expected.get("options")
    if isinstance(options, list):
        return options
    return None


_DASHES = str.maketrans(
    dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2015\u2212", "-")
)
_FREE_TEXT_LEAD_IN = re.compile(
    r"^[^\w\n]*(?:the |my )?(?:final |exact |correct )*answer[\s*]*(?:is\b|:)[\s:*]*",
    re.IGNORECASE | re.MULTILINE,
)


# A minus directly before a number, as in "-5", "-.5" or "-$5". "- 5" is not
# one, because it is how a list item starts.
_MINUS_SIGN = re.compile(
    r"(?<!\w)-(?=(?:[^\W\d_]{0,3}[$\u00a2-\u00a5\u20a0-\u20cf])?\.?\d)"
)
_INNER_APOSTROPHE = re.compile(r"(?<=[^\W_])['\u2018\u2019](?=[^\W\d_])")
_BLANK_BEFORE_PERCENT = re.compile(r"(?<=\d)[^\S\n]+(?=%)")
_SPACED_RANGE_DASH = re.compile(r"(?<=\d)[^\S\n]+-[^\S\n]+(?=\d)")
_LIST_ITEM = re.compile(r"\s*(?:[-*\u2022]|\d+[.)])\s")
# A bullet that comments on the answer instead of naming another one.
_NOTE_LINE = re.compile(
    r"\W*(?:[^\W\d_]+(?: [^\W\d_]+)?[\s*]*:"
    r"|(?:confidence|found|sources?|see|because|based|support(?:ed|ing)?|evidence"
    r"|explanation|reason(?:ing)?|(?:it|this) (?:is|was))\b)",
    re.IGNORECASE,
)
_INITIAL_DOT = re.compile(r"\b([^\W\d_])\.\s?(?=[^\W\d_]\b)")


def _normalize_free_text(text: str) -> str:
    """Drop case, accents, sentence punctuation and a leading article.

    Apostrophes inside words and the dots of initials vanish, so ``O'Brien``
    equals ``OBrien`` and ``U.S.A.`` equals ``USA``.

    Whatever can change the meaning stays: signs, units and symbols, and
    punctuation inside a number, such as the point in ``1.5``.
    """
    decomposed = unicodedata.normalize("NFD", text.translate(_DASHES).casefold())
    # The overlay that turns "=" into "\u2260" stays, and so does the breve that
    # makes the Cyrillic "\u0438" another letter.
    chars = [
        char
        for before, char in zip(" " + decomposed, decomposed, strict=False)
        if not "\u0300" <= char <= "\u036f"
        or char == "\u0338"
        or (before, char) == ("\u0438", "\u0306")
    ]
    value = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", "".join(chars))
    value = value.replace("`", " ")
    value = _BLANK_BEFORE_PERCENT.sub("", value)
    value = _SPACED_RANGE_DASH.sub("-", value)
    value = _INNER_APOSTROPHE.sub("", value)
    value = _INITIAL_DOT.sub(r"\1", value)
    # U+2212 is a symbol, not punctuation, so the loop below keeps it.
    value = _MINUS_SIGN.sub("\u2212", value)

    kept: list[str] = []
    for index, char in enumerate(value):
        if unicodedata.category(char).startswith("P") and char not in "%#&":
            before = value[index - 1 : index]
            in_number = value[index + 1 : index + 2].isdigit() and (
                before.isdigit() or (char == "." and not before.isalnum())
            )
            if not in_number:
                char = " "
        kept.append(char)
    normalized = " ".join("".join(kept).replace("&", " and ").split())
    return re.sub(r"^(?:the|an?) (?=\S)", "", normalized)


def _offers_another_answer(stated: str, following: str, *, bulleted: bool) -> bool:
    """Tell whether the line after the stated answer names a second candidate."""
    if re.match(r"\W*or\b", following, re.IGNORECASE):
        return True
    return bool(
        (bulleted or _LIST_ITEM.match(stated))
        and _LIST_ITEM.match(following)
        and not _NOTE_LINE.match(following)
    )


def _free_text_matches(answer_text: str, target_text: str) -> bool:
    target = _normalize_free_text(target_text)
    if not target:
        return answer_text.strip() == target_text.strip()
    if _normalize_free_text(answer_text) == target:
        return True
    lead_ins = list(_FREE_TEXT_LEAD_IN.finditer(answer_text))
    if not lead_ins:
        return False
    # A label such as "Exact Answer:" beats "the answer is", which can also start
    # an ordinary sentence. The last one of the stronger kind counts.
    labels = [match for match in lead_ins if ":" in match.group()]
    # Label and lead-in can come together: "Exact Answer: The answer is X".
    lead_in = (labels or lead_ins)[-1]
    lines = [line for line in answer_text[lead_in.end() :].splitlines() if line.strip()]
    if not lines:
        return False
    # The lead-in pattern also takes in a "*" that starts the next line.
    bulleted = re.search(r"\n\s*\*\s+$", lead_in.group()) is not None
    if len(lines) > 1 and _offers_another_answer(*lines[:2], bulleted=bulleted):
        return False
    stated = _FREE_TEXT_LEAD_IN.sub("", lines[0], count=1)
    return _normalize_free_text(stated) == target


_OOLONG_PREFIXES = {"label": "label", "user": "user", "date": "date"}
_OOLONG_MARKUP = re.compile(r"[*`\"'\[\]\u2018\u2019\u201c\u201d]")
_OOLONG_RELATION = re.compile(
    r"\b(?:(more|less) common(?: than)?|(?:the )?(same) frequency(?: as)?)(?!\w)"
)
_OOLONG_DATE_FORMATS = {
    "date": (
        "%m/%d/%Y",
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%B %d %Y",
        "%b %d %Y",
        "%d %B %Y",
        "%d %b %Y",
    ),
    "month_year": ("%B %Y", "%b %Y", "%m/%Y", "%Y-%m"),
}


def _clean_oolong_text(text: str) -> str:
    return _normalize_text(_OOLONG_MARKUP.sub("", text)).rstrip(". ")


def _stated_oolong_answer(answer_text: str, answer_type: str) -> str:
    """Return what follows the last ``Label:``/``Answer:`` style prefix.

    A prefix that starts a line or sentence, or a "final answer:", beats one
    inside a sentence, which can belong to a remark after the answer.
    """
    name = _OOLONG_PREFIXES.get(answer_type, "answer")
    text = _OOLONG_MARKUP.sub("", answer_text)
    # Inside a sentence, "user ID:" can belong to a remark about another user.
    user_id = r"(?:[ \t]+id)?" if answer_type == "user" else ""
    prefix = (
        r"(?:(?:the|my) )?(?:(?:final|exact|correct) )*"
        rf"(?:answer|{name}{user_id})\s*:"
    )
    leading = rf"(?:^[ \t>#|\u2022-]*|(?<=[.!?] )){prefix}|\bfinal answer\s*:"
    for pattern in (leading, rf"\b(?:answer|{name})\s*:"):
        stated = re.split(pattern, text, flags=re.IGNORECASE | re.MULTILINE)
        if len(stated) > 1:
            line = stated[-1].strip().split("\n", 1)[0]
            # "Answer: Label: X" repeats the prefix.
            text = re.sub(rf"^(?:{prefix}\s*)+", "", line, flags=re.IGNORECASE)
            break
    return _clean_oolong_text(text)


# A number cannot end in a separator or give one back, so that a long line of
# counts has only one reading.
_OOLONG_NUMBER = r"\d+(?:[.,]\d+)*+%?"
# Two counts, as in "12 vs. 7". A single number could be a name.
_OOLONG_COUNTS = rf"{_OOLONG_NUMBER}(?: (?:vs\.?|versus|to) {_OOLONG_NUMBER})+"
_OOLONG_FILLER = rf"\s*\({_OOLONG_COUNTS}\)|,\s*(?:{_OOLONG_COUNTS}|by far)"


def _names_side(text: str, side: str) -> bool:
    """Tell whether text names one side of a comparison, or leaves it out.

    Known filler around the name is ignored: "the label X", "X (12)",
    "X (12 vs. 7)", "X, by far" and, for a period, "before D than after D". Any
    other remark could take the answer back, or be the name of another side,
    so it is not filler.
    """
    if text in ("", side):
        return True
    text = re.sub(r"^(?:the )?(?:label )?", "", text)
    filler = _OOLONG_FILLER
    if side.startswith("before "):
        period = re.escape(side.removeprefix("before "))
        than = r"|,?\s+(?:than|as|(?:as )?compared (?:to|with)) after"
        filler += rf"{than}(?: (?:{period}|that date|it))?"
    # One count may follow the name, as in "X (12)". Alone it could be a name.
    name = rf"{re.escape(side)}(?: \({_OOLONG_NUMBER}\))?"
    return re.fullmatch(rf"(?:{name})?(?:{filler})*", text) is not None


def _oolong_relation(text: str, *, subject: str, reference: str) -> str | None:
    """Read ``[subject is] more common than [reference]``, in either direction."""
    matches = list(_OOLONG_RELATION.finditer(text))
    if len(matches) != 1:
        return None
    match = matches[0]
    relation = match.group(1) or match.group(2)
    left = re.sub(r"\s*\b(?:is|was)$", "", text[: match.start()].strip())
    right = text[match.end() :].strip()
    if _names_side(left, subject) and _names_side(right, reference):
        return relation
    if (
        reference
        and left
        and _names_side(left, reference)
        and _names_side(right, subject)
    ):
        return {"more": "less", "less": "more"}.get(relation, relation)
    return None


def _oolong_value(text: str, expected: dict[str, Any]) -> str | None:
    """Reduce cleaned text to a comparable value, or None if it is not one."""
    answer_type = str(expected.get("answer_type") or "")
    if answer_type == "comparison":
        return _oolong_relation(
            text,
            subject=_clean_oolong_text(str(expected.get("subject") or "")),
            reference=_clean_oolong_text(str(expected.get("reference") or "")),
        )
    if answer_type in ("numeric", "user"):
        if answer_type == "user":
            text = re.sub(r"^user\s+(?:id\s*:?\s*)?", "", text)
        if re.fullmatch(r"-?\d+(?:\.0+)?|-?\d{1,3}(?:,\d{3})+(?:\.0+)?", text):
            return str(int(text.split(".")[0].replace(",", "")))
        return None
    if answer_type in _OOLONG_DATE_FORMATS:
        for date_format in _OOLONG_DATE_FORMATS[answer_type]:
            try:
                parsed = datetime.strptime(text.replace(",", ""), date_format).replace(
                    tzinfo=UTC
                )
            except ValueError:
                continue
            return parsed.date().isoformat()
        return None
    return text or None


def _score_oolong(answer_text: str, expected: dict[str, Any]) -> tuple[bool, str]:
    answer_type = str(expected.get("answer_type") or "")
    targets = {
        _oolong_value(_clean_oolong_text(str(value)), expected)
        for value in expected.get("values") or []
    }
    if not targets or None in targets:
        raise ValueError(f"Unusable OOLONG gold answer: {expected!r}")
    stated = _stated_oolong_answer(answer_text, answer_type)
    # Several gold labels are a tie: any of them is right, and so is a list of
    # them. One label outside the tie makes the answer wrong.
    parts = stated.split(",") if answer_type == "label" else [stated]
    observed = [_oolong_value(part.strip(), expected) for part in parts]
    ok = all(value in targets for value in observed)
    return ok, f"observed={observed!r}, targets={sorted(map(str, targets))!r}"


def score_answer(
    answer: str | None, expected: dict[str, Any] | None
) -> tuple[float, bool, str]:
    """Score an answer against an expected specification.

    Returns (score_0_to_100, is_correct, detail_string).
    """
    if expected is None:
        return 0.0, False, "no_expected"

    kind = str(expected.get("kind") or "").strip().lower()
    answer_text = str(answer or "")

    if kind == "numeric":
        target = float(expected["value"])
        tolerance = float(expected["tolerance"]) if "tolerance" in expected else 0.0
        parsed = _extract_first_number(answer_text)
        if parsed is None:
            return 0.0, False, "no_numeric_value"
        ok = abs(parsed - target) <= tolerance
        return (
            (100.0 if ok else 0.0),
            ok,
            f"parsed={parsed}, target={target}, tolerance={tolerance}",
        )

    if kind == "exact":
        observed = _normalize_text(answer_text)
        target = _normalize_text(str(expected.get("value") or ""))
        ok = observed == target
        return (100.0 if ok else 0.0), ok, f"observed={observed!r}, target={target!r}"

    if kind == "normalized":
        target_text = str(expected.get("value") or "")
        ok = _free_text_matches(answer_text, target_text)
        return (
            (100.0 if ok else 0.0),
            ok,
            f"observed={answer_text!r}, target={target_text!r}",
        )

    if kind == "oolong":
        ok, detail = _score_oolong(answer_text, expected)
        return (100.0 if ok else 0.0), ok, detail

    if kind == "contains":
        observed = _normalize_text(answer_text)
        target = _normalize_text(str(expected.get("value") or ""))
        ok = target in observed
        return (
            (100.0 if ok else 0.0),
            ok,
            f"observed={observed!r}, target_substring={target!r}",
        )

    if kind == "one_of":
        options_raw = _one_of_values(expected)
        if not isinstance(options_raw, list):
            return 0.0, False, "values_or_options_missing"
        options = {_normalize_text(str(item)) for item in options_raw}
        observed = _normalize_text(answer_text)
        ok = observed in options
        return (
            (100.0 if ok else 0.0),
            ok,
            f"observed={observed!r}, options={sorted(options)!r}",
        )

    if kind == "set_match":
        expected_pairs = _parse_expected_pairs(expected.get("values"))
        if expected_pairs is None:
            return 0.0, False, "values_missing_or_invalid"
        observed_pairs = _parse_observed_pairs(answer_text)
        ok = observed_pairs == expected_pairs
        if ok:
            return 100.0, True, f"pair_count={len(expected_pairs)}"
        missing = sorted(expected_pairs - observed_pairs)
        extra = sorted(observed_pairs - expected_pairs)
        detail = (
            f"missing={missing[:6]!r}, extra={extra[:6]!r}, "
            f"expected_count={len(expected_pairs)}, observed_count={len(observed_pairs)}"
        )
        return 0.0, False, detail

    return 0.0, False, f"unsupported_kind={kind!r}"
