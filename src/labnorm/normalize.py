from __future__ import annotations

import re
import unicodedata
from collections import Counter


_SPACE_RE = re.compile(r"\s+")
_UNIT_SEPARATOR_RE = re.compile(r"\s*[;|]\s*")
_PUNCT_RE = re.compile(r"[\[\]{}()／/\\,;:]+")
_TOKEN_RE = re.compile(r"[a-zа-яё0-9#%]+", re.IGNORECASE)

_UNIT_MAP = {
    "%": "%",
    "10^9/л": "10^9/L",
    "10^9/l": "10^9/L",
    "10^9кл/л": "10^9/L",
    "10^12/л": "10^12/L",
    "10^12/l": "10^12/L",
    "10^12кл/л": "10^12/L",
    "ед/л": "U/L",
    "u/l": "U/L",
    "г/л": "g/L",
    "g/l": "g/L",
    "г/дл": "g/dL",
    "g/dl": "g/dL",
    "фл": "fL",
    "fl": "fL",
    "пг": "pg",
    "pg": "pg",
    "mg/dl": "mg/dL",
    "mg/l": "mg/L",
    "мг/л": "mg/L",
    "mmol/l": "mmol/L",
    "ммоль/л": "mmol/L",
    "мкмоль/л": "umol/L",
    "µmol/l": "umol/L",
    "μmol/l": "umol/L",
    "umol/l": "umol/L",
    "ng/ml": "ng/mL",
    "нг/мл": "ng/mL",
    "мкг/л": "ug/L",
    "µg/l": "ug/L",
    "μg/l": "ug/L",
    "ug/l": "ug/L",
    "µg/dl": "ug/dL",
    "μg/dl": "ug/dL",
    "ug/dl": "ug/dL",
    "pg/ml": "pg/mL",
    "pmol/l": "pmol/L",
    "пмоль/л": "pmol/L",
    "мед/л": "mIU/L",
    "miu/l": "mIU/L",
    "мкме/мл": "uIU/mL",
    "uiu/ml": "uIU/mL",
    "µiu/ml": "uIU/mL",
    "μiu/ml": "uIU/mL",
    "мм/ч": "mm/h",
    "mm/h": "mm/h",
}

_SAMPLE_MAP = {
    "blood": "blood",
    "venous blood": "blood",
    "serum": "blood",
    "plasma": "blood",
    "urine": "urine",
    "whole blood": "whole_blood",
}


def normalize_text(value: object) -> str:
    text = "" if value is None else str(value)
    text = unicodedata.normalize("NFKC", text).lower().replace("ё", "е")
    text = text.replace("µ", "u").replace("μ", "u")
    text = text.replace("-", " ")
    text = _PUNCT_RE.sub(" ", text)
    return _SPACE_RE.sub(" ", text).strip()


def normalize_unit(value: object) -> str:
    raw = "" if value is None else str(value).strip()
    key = unicodedata.normalize("NFKC", raw).lower().replace("µ", "u").replace("μ", "u")
    key = _SPACE_RE.sub("", key)
    return _UNIT_MAP.get(key, raw)


def normalize_unit_options(value: object) -> tuple[str, ...]:
    raw = "" if value is None else str(value).strip()
    values = [normalize_unit(part) for part in _UNIT_SEPARATOR_RE.split(raw) if part.strip()]
    return tuple(dict.fromkeys(value for value in values if value))


def normalize_sample(value: object) -> str:
    sample = normalize_text(value)
    return _SAMPLE_MAP.get(sample, sample.replace(" ", "_"))


def tokens(value: str) -> list[str]:
    return _TOKEN_RE.findall(normalize_text(value))


def token_counter(value: str) -> Counter[str]:
    return Counter(tokens(value))


def char_ngrams(value: str, n: int = 3) -> Counter[str]:
    text = f"  {normalize_text(value)}  "
    if len(text) <= n:
        return Counter([text.strip()])
    return Counter(text[i : i + n] for i in range(len(text) - n + 1))


def cosine(left: Counter[str], right: Counter[str]) -> float:
    if not left or not right:
        return 0.0
    dot = sum(left[k] * right.get(k, 0) for k in left)
    left_norm = sum(v * v for v in left.values()) ** 0.5
    right_norm = sum(v * v for v in right.values()) ** 0.5
    return dot / (left_norm * right_norm) if left_norm and right_norm else 0.0
