from __future__ import annotations

import time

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
_MORE = _oolong(
    "comparison", "more common than", subject="incorrect", reference="correct"
)
_BEFORE = _oolong(
    "comparison", "more common", subject="spam", reference="before 2024-12-20"
)
_SAME = _oolong("comparison", "same frequency as", subject="spam", reference="ham")
_SAME_BEFORE = _oolong(
    "comparison", "the same frequency", subject="spam", reference="before 2024-12-20"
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
        # A prefix inside a later sentence does not replace the stated answer.
        ("User: 44106\n\nCounts by user:\n44106: 15", _oolong("user", "44106")),
        (
            "Label: spam\n\nEach item has a label: spam or ham",
            _oolong("label", "spam"),
        ),
        ("Answer: 41\nI checked each answer: all match", _oolong("numeric", "41")),
        ("Answer: Label: spam", _oolong("label", "spam")),
        ("**Answer:**\n\n41", _oolong("numeric", "41")),
        ("I counted. User ID: 44106", _oolong("user", "44106")),
        ("Final User ID: 44106", _oolong("user", "44106")),
        ("\u2022 User ID: 44106", _oolong("user", "44106")),
        ("I counted, so my answer: 41", _oolong("numeric", "41")),
        # A later correction still counts.
        ("Answer: 40\n**Final Answer:** 41", _oolong("numeric", "41")),
        ("Answer: 40\nI recounted. Answer: 41", _oolong("numeric", "41")),
        ("Answer: 40\nSo the final answer: 41", _oolong("numeric", "41")),
        ("Answer: 40\n- The correct answer: 41", _oolong("numeric", "41")),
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
        ("Answer: 2022-10", _oolong("month_year", "October 2022")),
        ("Answer: 10/2022", _oolong("month_year", "October 2022")),
        ("Answer: label 'incorrect' is less common than label 'correct'", _LESS),
        ("incorrect is less common than the label correct", _LESS),
        ("incorrect is less common than correct (7 vs. 12)", _LESS),
        ("less common than (7 vs. 12)", _LESS),
        ("incorrect is less common than correct, by far", _LESS),
        ("label correct is more common than label incorrect (12 vs. 7)", _LESS),
        (
            "spam is more common before 2024-12-20 than after 2024-12-20",
            _BEFORE,
        ),
        (
            "spam was more common before 2024-12-20, as compared to after 2024-12-20",
            _BEFORE,
        ),
        ("incorrect is more common than correct (12 vs. 7)", _MORE),
        ("incorrect is more common than correct, 12 to 7", _MORE),
        (
            "spam is more common before 2024-12-20 than after 2024-12-20 (12 vs. 7)",
            _BEFORE,
        ),
        ("spam is more common before 2024-12-20 than after", _BEFORE),
        ("spam is more common before 2024-12-20 than after that date", _BEFORE),
        ("spam is more common before 2024-12-20 than after it", _BEFORE),
        ("Answer: incorrect (12) is more common than correct (7)", _MORE),
        ("Answer: correct (7) is less common than incorrect (12)", _MORE),
        ("same frequency as", _SAME),
        ("Answer: ham is the same frequency as spam", _SAME),
        ("Answer: spam is the same frequency as ham", _SAME),
        ("same frequency", _SAME_BEFORE),
        ("Answer: spam is the same frequency before 2024-12-20", _SAME_BEFORE),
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
        ("User: 5\nThe runner-up user: 44106", _oolong("user", "44106")),
        ("Label: ham\nEach item has a label: spam", _oolong("label", "spam")),
        # An empty prefix does not take its value from a later remark.
        ("Label:\nEach item has a label: spam", _oolong("label", "spam")),
        ("Label:\n\nEach item has a label: spam", _oolong("label", "spam")),
        ("Answer: 41\nFinal Answer: 42", _oolong("numeric", "41")),
        ("Date: 10/12/2023", _oolong("date", "2023-10-21")),
        ("Answer: October 2023", _oolong("month_year", "October 2022")),
        ("Answer: incorrect is more common than correct", _LESS),
        ("Answer: correct is less common than incorrect", _LESS),
        ("Answer: incorrect is not less common than correct", _LESS),
        ("less common than or more common than", _LESS),
        ("Answer: spam is more common after 2024-12-20", _BEFORE),
        ("label correct is less common than label incorrect", _LESS),
        ("incorrect is less common than correct, or not", _LESS),
        ("incorrect is less common than spam (7 vs. 12)", _LESS),
        ("spam is more common after 2024-12-20 than before 2024-12-20", _BEFORE),
        # A side in parentheses is named, not left out.
        ("Answer: (correct) is more common than (incorrect)", _MORE),
        ("Answer: label (correct) is more common than label (incorrect)", _MORE),
        ("Answer: incorrect is more common than (spam)", _MORE),
        ("Answer: incorrect is more common than (12)", _MORE),
        ("Answer: (12) is more common than (7)", _MORE),
        ("Answer: correct (12) is more common than incorrect (7)", _MORE),
        ("Answer: spam is more common (after 2024-12-20)", _BEFORE),
        # Filler that takes the answer back.
        ("incorrect is more common than correct, maybe less", _MORE),
        ("incorrect is more common than correct, actually no", _MORE),
        ("incorrect is more common than correct, which is false", _MORE),
        ("incorrect is more common than correct, while correct is commoner", _MORE),
        ("incorrect is more common than correct (actually less)", _MORE),
        (
            "incorrect is more common than correct (actually it is the other way round)",
            _MORE,
        ),
        (
            "spam is more common before 2024-12-20 than after 2024-12-20, or not",
            _BEFORE,
        ),
        ("spam is more common before 2024-12-20 than after 2024-12-21", _BEFORE),
        ("Answer: spam is more common than ham", _SAME),
        ("more common", _SAME_BEFORE),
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
        ("x = 5", "x \u2260 5"),
        ("x \u2208 A", "x \u2209 A"),
        ("\u043c\u043e\u0438", "\u043c\u043e\u0439"),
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


@pytest.mark.parametrize("filler", ["\n" * 50_000, "| --- | --- |\n" * 10_000])
def test_long_runs_without_words_are_scored_quickly(filler: str) -> None:
    started = time.perf_counter()
    assert _is_correct(
        f"Answer: 1988\n{filler}", {"kind": "normalized", "value": "1988"}
    )
    # Reading the run again from every line would take a minute or more.
    assert time.perf_counter() - started < 5


@pytest.mark.parametrize(
    "answer",
    [
        "incorrect is more common than correct, 1 to 2" + ",3 to 4" * 25 + " x",
        "incorrect, 1 to 2" + ",3 to 4" * 25 + " x is more common than correct",
    ],
)
def test_runs_of_counts_have_one_reading(answer: str) -> None:
    started = time.perf_counter()
    assert not _is_correct(f"Answer: {answer}", _MORE)
    # Trying every way to split the counts doubles the time with each count.
    assert time.perf_counter() - started < 1


@pytest.mark.parametrize("filler", ["\n" * 100_000, "> \n" * 100_000])
def test_long_runs_before_a_user_id_are_scored_quickly(filler: str) -> None:
    started = time.perf_counter()
    assert _is_correct(f"{filler}User: 41", _oolong("user", "41"))
    # Reading the run again from every line would take a minute or more.
    assert time.perf_counter() - started < 5
