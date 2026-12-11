"""Loading the TV data set and normalising raw strings.

The ``model_id`` attribute is kept on each product for evaluation only: nothing
in the detection pipeline (representations, LSH, matcher) may read it.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "TVs-all-merged.json"


@dataclass
class Product:
    idx: int
    shop: str
    title: str
    features: Dict[str, str]
    model_id: str = field(repr=False)  # gold label, evaluation only


def load_products(path: Path = DEFAULT_DATA_PATH) -> List[Product]:
    """Flatten the ``{modelID: [descriptions]}`` JSON into a list of products."""
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    products: List[Product] = []
    for model_id, descriptions in raw.items():
        for d in descriptions:
            products.append(
                Product(
                    idx=len(products),
                    shop=d["shop"],
                    title=d["title"],
                    features=dict(d.get("featuresMap", {})),
                    model_id=model_id,
                )
            )
    return products


# --------------------------------------------------------------------------- #
# String normalisation
# --------------------------------------------------------------------------- #
_FRACTION = re.compile(r"(\d+)-(\d+)/(\d+)")  # 28-1/2" -> 28.5"
_INCH = re.compile(r'(\d)\s*(?:"|”|\'\'|-?\s*inch(?:es)?\b|-?\s*in\.)', re.I)
_HERTZ = re.compile(r"(\d)\s*-?\s*hz\b", re.I)
_POUNDS = re.compile(r"(\d)\s*(?:lbs?\.?|pounds?)\b", re.I)

# Shop names and boilerplate that appear in titles but say nothing about the product.
_TITLE_NOISE = re.compile(
    r"\b(?:newegg\.com|newegg|best\s*buy|bestbuy|thenerds\.net|thenerds|amazon(?:\.com)?|"
    r"refurbished|lcd tvs|led tvs|plasma tvs|inc\.?)\b",
    re.I,
)


def normalise_units(text: str) -> str:
    """Lower-case, resolve mixed fractions and unify inch / hertz / pound notations."""
    text = _FRACTION.sub(lambda m: f"{int(m[1]) + int(m[2]) / int(m[3]):.1f}", text.lower())
    text = _INCH.sub(r"\1inch", text)
    text = _HERTZ.sub(r"\1hz", text)
    text = _POUNDS.sub(r"\1lb", text)
    return text


def clean_title(title: str) -> str:
    """Title with shop names removed, units unified and punctuation dropped."""
    text = _TITLE_NOISE.sub(" ", title)
    text = normalise_units(text)
    text = re.sub(r"[^a-z0-9. ]+", " ", text)
    text = re.sub(r"(?<![0-9])\.|\.(?![0-9])", " ", text)  # keep decimal points only
    return re.sub(r"\s+", " ", text).strip()


def canonical_key(key: str) -> str:
    """Key with case, trailing colons and whitespace normalised."""
    return re.sub(r"\s+", " ", key.strip().rstrip(":").lower())
