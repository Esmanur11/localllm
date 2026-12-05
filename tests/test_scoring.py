"""Unit tests for src/eval/scoring.py.   Run:  python -m pytest tests/ -q"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from src.eval.scoring import score  # noqa: E402

ITEMS = {json.loads(l)["id"]: json.loads(l) for l in
         (Path(__file__).parents[1] / "src/eval/test_set.jsonl").read_text(encoding="utf-8").splitlines() if l}

CASES = [
    ("tr_fact_01", "Türkiye'nin başkenti Ankara'dır.\nFinal answer: Ankara", 1),
    ("tr_fact_01", "Final answer: İstanbul", 0),
    ("tr_fact_03", "Final answer: ATATÜRK", 1),
    ("tr_fact_07", "Final answer: Ağrı Dağı (5137 m)", 1),
    ("tr_fact_09", "Final answer: 299.792 km/s", 1),          # Turkish thousands separator
    ("tr_fact_09", "Final answer: 150.000 km/s", 0),
    ("en_math_05", "Final answer: 180,000 requests", 1),       # English thousands separator
    ("en_math_06", "Final answer: 7,5", 1),                    # Turkish decimal comma
    ("en_reason_01", "The ball costs 10 cents.\nFinal answer: 10", 0),   # the classic wrong answer
    ("en_reason_01", "Final answer: $0.05", 1),
    ("en_reason_04", "Final answer: one sister", 1),
    ("tr_reason_03", "Final answer: Sali", 1),
    ("en_fact_07", "Final answer: O(log n)", 1),
    ("en_fact_01", "Final answer: Ag", 0),
    ("en_fact_05", "Final answer: Central Processing Unit", 1),
    ("tr_fact_05", "Final answer: Karadeniz ile Marmara Denizi", 1),
    ("tr_fact_05", "Final answer: Karadeniz ve Ege", 0),
    ("en_format_01", '["red", "green", "blue"]', 1),
    ("en_format_01", "```json\n[\"blue\",\"red\",\"green\"]\n```", 1),
    ("en_format_01", "The colors are red, green and blue.", 0),
    ("tr_format_01", "EVET", 1),
    ("tr_format_01", "Evet, 17 asaldır.", 0),
    ("en_format_03", '{"city": "Tokyo", "country": "Japan"}', 1),
    ("tr_format_03", "1, 2, 3, 4, 5", 1),
    ("tr_format_03", "Sayılar: 1, 2, 3, 4, 5", 0),
    ("tr_format_02", "The cat is on the table.", 1),
]


def test_cases():
    for item_id, response, expected in CASES:
        assert score(response, ITEMS[item_id]) == expected, (item_id, response)


def test_long_items_not_scored():
    assert score("anything", ITEMS["en_long_01"]) is None


def test_every_item_has_a_valid_scoring():
    for it in ITEMS.values():
        assert it["scoring"] in {"exact", "keywords_all", "numeric", "json_set", "json_fields", "regex", "none"}


def test_schema():
    for it in ITEMS.values():
        for key in ("id", "lang", "category", "question", "reference_answer", "scoring", "source"):
            assert key in it, (it["id"], key)
        assert it["lang"] in {"tr", "en"}
    assert 50 <= len(ITEMS) <= 100


def test_corrected_gsm8k_reference():
    item = ITEMS["gsm8k_1309"]
    assert item["reference_answer"] == 2180
    assert score("Final answer: $2,180", item) == 1.0
