"""Automatic scoring of model answers against the reference answers in test_set.jsonl.

Every test item has a "scoring" field that picks one of the functions below.
All scorers return 1.0 (correct) or 0.0 (wrong); items with scoring "none"
return None and are left out of the accuracy (they are only used for tokens/s).
"""
import json
import math
import re
import unicodedata

FINAL_RE = re.compile(r"(final answer|nihai cevap|cevap)\s*[:：]\s*(.+)", re.IGNORECASE)


def normalize(text: str) -> str:
    """Lowercase (Turkish-aware), strip accents-insensitive punctuation, collapse spaces."""
    text = str(text).replace("İ", "i").replace("I", "ı").lower()
    text = text.replace("ı", "i")  # treat dotless i like i so "Sali" == "Salı"
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def extract_final(response: str) -> str:
    """Return the text after the last 'Final answer:' line; if there is none, the whole response."""
    matches = FINAL_RE.findall(response or "")
    if matches:
        return matches[-1][1].strip()
    return (response or "").strip()


def _contains_phrase(haystack: str, phrase: str) -> bool:
    return re.search(r"\b" + re.escape(normalize(phrase)) + r"\b", normalize(haystack)) is not None


def _number_candidates(token: str):
    """'180.000' -> {180.0, 180000.0}; '3,5' -> {3.5, 35.0}. Both readings are tried
    because Turkish uses '.' for thousands and ',' for decimals, English the opposite."""
    token = token.strip(".,")
    cands = set()
    for thousands, decimal in ((",", "."), (".", ",")):
        t = token.replace(thousands, "").replace(decimal, ".")
        try:
            cands.add(float(t))
        except ValueError:
            pass
    return cands


def score_exact(response, item):
    final = extract_final(response)
    golds = [item["reference_answer"]] + item.get("aliases", [])
    return 1.0 if any(_contains_phrase(final, str(g)) for g in golds) else 0.0


def score_keywords_all(response, item):
    final = extract_final(response)
    return 1.0 if all(_contains_phrase(final, k) for k in item["reference_answer"]) else 0.0


def score_numeric(response, item):
    final = extract_final(response)
    numbers = re.findall(r"-?\d[\d.,]*", final)
    golds = [item["reference_answer"]] + [a for a in item.get("aliases", []) if isinstance(a, (int, float))]
    words = [a for a in item.get("aliases", []) if isinstance(a, str)]
    if words and any(_contains_phrase(final, w) for w in words):
        return 1.0
    if not numbers:
        return 0.0
    rel_tol = item.get("rel_tol", 1e-6)
    last = _number_candidates(numbers[-1])  # the last number is taken as the answer
    for g in golds:
        if any(math.isclose(c, float(g), rel_tol=rel_tol, abs_tol=1e-9) for c in last):
            return 1.0
    return 0.0


def _parse_json(response):
    text = (response or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)  # tolerate a ```json fence
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def score_json_set(response, item):
    data = _parse_json(response)
    if not isinstance(data, list):
        return 0.0
    return 1.0 if {normalize(x) for x in data} == {normalize(x) for x in item["reference_answer"]} else 0.0


def score_json_fields(response, item):
    data = _parse_json(response)
    if not isinstance(data, dict):
        return 0.0
    for key, val in item["reference_answer"].items():
        if normalize(data.get(key, "")) != normalize(val):
            return 0.0
    return 1.0


def score_regex(response, item):
    return 1.0 if re.match(item["reference_answer"], (response or "").strip(), re.DOTALL) else 0.0


SCORERS = {
    "exact": score_exact,
    "keywords_all": score_keywords_all,
    "numeric": score_numeric,
    "json_set": score_json_set,
    "json_fields": score_json_fields,
    "regex": score_regex,
}


def score(response, item):
    if item["scoring"] == "none":
        return None
    return SCORERS[item["scoring"]](response, item)
