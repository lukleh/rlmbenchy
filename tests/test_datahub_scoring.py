from __future__ import annotations

import pytest

from rlmbenchy.datahub.scoring import score_answer


def test_score_answer_one_of_accepts_options_alias() -> None:
    score, ok, detail = score_answer(
        "Yes",
        {"kind": "one_of", "options": ["yes", "maybe"]},
    )

    assert score == 100.0
    assert ok is True
    assert "yes" in detail


def _is_correct(answer: str | None, expected: dict[str, object]) -> bool:
    return score_answer(answer, expected)[1]


def _oolong(answer_type: str, *values: str, **sides: str) -> dict[str, object]:
    return {
        "kind": "oolong",
        "answer_type": answer_type,
        "values": list(values),
        **sides,
    }


_LESS = _oolong(
    "comparison", "less common than", subject="incorrect", reference="correct"
)
_BEFORE = _oolong(
    "comparison", "more common", subject="spam", reference="before 2024-12-20"
)
_TIE = _oolong("label", "Sci/Tech", "World")


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("incorrect", _oolong("label", "incorrect")),
        ("Label: incorrect", _oolong("label", "incorrect")),
        ("I counted 9.\n\n**Label: Incorrect**.", _oolong("label", "incorrect")),
        ("['incorrect']", _oolong("label", "incorrect")),
        ("Label: World", _TIE),
        ("Label: World, Sci/Tech", _TIE),
        ("Answer: 41", _oolong("numeric", "41")),
        ("**Answer:** [41]\n\nThat is the count.", _oolong("numeric", "41")),
        ("Answer: 1,041", _oolong("numeric", "1041")),
        ("Answer: 40\nAnswer: 41", _oolong("numeric", "41")),
        ("User: 44106", _oolong("user", "44106")),
        ("User 44106", _oolong("user", "44106")),
        ("User ID: 44106", _oolong("user", "44106")),
        ("User: User ID: 44106", _oolong("user", "44106")),
        ("Answer: User ID 44106", _oolong("user", "44106")),
        ("I counted.\n**User ID:** 44106", _oolong("user", "44106")),
        ("User: 44106\n(User ID: 44106)", _oolong("user", "44106")),
        ("User: 44106\nInstances per user ID: 12", _oolong("user", "44106")),
        ("Date: Oct 21, 2023", _oolong("date", "2023-10-21")),
        ("Date: 21 October 2023", _oolong("date", "2023-10-21")),
        ("Date: 2023/10/21", _oolong("date", "2023-10-21")),
        ("Date: 10/21/2023", _oolong("date", "2023-10-21")),
        ("Date: October 21, 2023", _oolong("date", "2023-10-21")),
        ("Answer: October 2022", _oolong("month_year", "October 2022")),
        ("Answer: Oct 2022", _oolong("month_year", "October 2022")),
        ("less common than", _LESS),
        ("Answer: incorrect is less common than correct", _LESS),
        ("Answer: 'incorrect' is [less common than] 'correct'.", _LESS),
        ("Answer: correct is more common than incorrect", _LESS),
        ("Answer: spam is more common before 2024-12-20", _BEFORE),
        ("more common", _BEFORE),
    ],
)
def test_oolong_accepts_correct_answers(
    answer: str, expected: dict[str, object]
) -> None:
    assert _is_correct(answer, expected)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (None, _oolong("label", "incorrect")),
        ("", _oolong("label", "incorrect")),
        ("Label:", _oolong("label", "incorrect")),
        # A substring match would accept these two.
        ("Label: incorrect", _oolong("label", "correct")),
        ("Label: not correct", _oolong("label", "correct")),
        ("Label: correct, incorrect", _oolong("label", "correct")),
        ("Label: World, Sports", _TIE),
        ("Answer: 41\nAnswer: 42", _oolong("numeric", "41")),
        ("Answer: 41 or 42", _oolong("numeric", "41")),
        ("Answer: 4.1", _oolong("numeric", "4")),
        ("Answer: -41", _oolong("numeric", "41")),
        ("Answer: 141", _oolong("numeric", "41")),
        ("User: 4410", _oolong("user", "44106")),
        ("User: 5\nRunner-up user ID: 44106", _oolong("user", "44106")),
        ("Date: 10/12/2023", _oolong("date", "2023-10-21")),
        ("Answer: October 2023", _oolong("month_year", "October 2022")),
        ("Answer: incorrect is more common than correct", _LESS),
        ("Answer: correct is less common than incorrect", _LESS),
        ("Answer: incorrect is not less common than correct", _LESS),
        ("less common than or more common than", _LESS),
        ("Answer: spam is more common after 2024-12-20", _BEFORE),
    ],
)
def test_oolong_rejects_wrong_answers(
    answer: str | None, expected: dict[str, object]
) -> None:
    assert not _is_correct(answer, expected)


@pytest.mark.parametrize("values", [[], ["about forty"]])
def test_oolong_refuses_a_gold_answer_it_cannot_read(values: list[str]) -> None:
    with pytest.raises(ValueError, match="gold answer"):
        score_answer("41", _oolong("numeric", *values))


@pytest.mark.parametrize(
    ("answer", "gold"),
    [
        ("Queen Arwa university", "Queen Arwa University"),
        ("The answer is 1988.", "1988"),
        ("**Exact Answer:** 1988\nConfidence: 90%", "1988"),
        ("Explanation: see doc 3.\nExact Answer: The Beatles", "Beatles"),
        ("Jose Nunez", "José Núñez"),
        ("Smith & Sons", "Smith and Sons"),
        ("1990-1995", "1990–1995"),
        ("12000", "12,000"),
        ("“Blue Moon”", "Blue Moon"),
        ("A", "A"),
        (
            "Exact Answer: 1988\nConfidence: 90%\nThe answer is supported by doc 3.",
            "1988",
        ),
        ("USA", "U.S.A."),
        ("JRR Tolkien", "J. R. R. Tolkien"),
        ("OBrien", "O\u2019Brien"),
        ("Answer:\n- 1988", "1988"),
        ("Answer:\n- 1988\n- Confidence: 90%", "1988"),
        ("Answer: 1988\n- Found in doc 3", "1988"),
        ("Answer:\n- 1988\n- Found in doc 3", "1988"),
        ("Answer:\n- 1988\n- It is supported by doc 3", "1988"),
        ("Answer:\n* 1988\n* Confidence score (0-100): 95", "1988"),
        ("1980's", "1980s"),
        ("Exact Answer: `1988`", "1988"),
        ("Exact Answer: The answer is 1988.", "1988"),
        ("94 %", "94%"),
        ("1988 \u2013 96", "1988-96"),
    ],
)
def test_normalized_accepts_the_same_answer_written_differently(
    answer: str, gold: str
) -> None:
    assert _is_correct(answer, {"kind": "normalized", "value": gold})


@pytest.mark.parametrize(
    ("answer", "gold"),
    [
        (None, "1988"),
        ("", "1988"),
        ("The answer is not 1988.", "1988"),
        ("1988 or 1989", "1988"),
        ("I am not sure the answer is 1988", "1988"),
        ("Answer: 1988\nAnswer: 1989", "1988"),
        ("Answer:\n- 1988\n- 1989", "1988"),
        ("Answer:\n* 1988\n* 1989", "1988"),
        ("Answer: 1988\nor 1989", "1988"),
        ("Exact Answer: The answer is not 1988", "1988"),
        ("62", "6'2\""),
        ("-\u20b95", "\u20b95"),
        ("-US$5", "US$5"),
        ("5 -3", "5-3"),
        ("15", "1.5"),
        ("1 5", "1.5"),
        ("-5", "5"),
        ("-$5", "$5"),
        ("-\u20ac5 million", "\u20ac5 million"),
        ("-.5", ".5"),
        ("Exact Answer: 1989\nThe answer is 1988", "1988"),
        ("5%", "5"),
        ("$5", "5"),
        ("10²", "102"),
        ("C", "C++"),
        ("C", "C#"),
        ("1990 1995", "1990-1995"),
        ("Arwa University", "Queen Arwa University"),
    ],
)
def test_normalized_rejects_a_different_answer(answer: str | None, gold: str) -> None:
    assert not _is_correct(answer, {"kind": "normalized", "value": gold})
