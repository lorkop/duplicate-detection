"""Product representations (the sets that are MinHashed in each LSH pass).

Two new views are proposed:

* ``title_qgrams``  - character q-grams taken within each word of the cleaned
  title, after removing generic category words (Pass A). Matches model codes
  that are written slightly differently without any model-word extraction.
* ``attributes``    - normalised ``attribute=value`` tokens built from a small set
  of attributes whose keys are mapped across shops, filled in from the title
  when the key-value pairs lack them (Pass B).

``model_words`` reimplements the MSMP+ representation (title model words plus
numeric value model words) and is used only as a baseline.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from .data import Product, canonical_key, clean_title, normalise_units

# --------------------------------------------------------------------------- #
# Attribute extraction
# --------------------------------------------------------------------------- #
_NUM = re.compile(r"\d+(?:\.\d+)?")
_RES_CLASSES = {"480": "480", "720": "720", "768": "720", "1080": "1080", "2160": "2160"}
_PANEL_ORDER = ("oled", "plasma", "dlp", "led", "lcd")


def _first_number(v: str) -> Optional[float]:
    m = _NUM.search(v)
    return float(m.group()) if m else None


def _parse_brand(v: str) -> Optional[str]:
    m = re.search(r"[a-z]+", v.lower())
    return m.group() if m else None


def _parse_size(v: str) -> Optional[str]:
    n = _first_number(v)
    return str(int(round(n))) if n and 10 <= n <= 120 else None


def _parse_refresh(v: str) -> Optional[str]:
    v = normalise_units(v)
    m = re.search(r"(\d+)hz", v) or re.search(r"\b(\d{2,3})\b", v)
    return m.group(1) if m else None


def _parse_vres(v: str) -> Optional[str]:
    v = v.lower()
    m = re.search(r"(\d{3,4})\s*x\s*(\d{3,4})", v)
    if m:
        return _RES_CLASSES.get(m.group(2))
    if "4k" in v or "uhd" in v:
        return "2160"
    for n in re.findall(r"\d{3,4}", v):
        if n in _RES_CLASSES:
            return _RES_CLASSES[n]
    return None


def _parse_aspect(v: str) -> Optional[str]:
    m = re.search(r"(\d+)\s*:\s*(\d+)", v)
    return f"{m.group(1)}:{m.group(2)}" if m else None


def _parse_count(v: str) -> Optional[str]:
    m = re.match(r"\s*(\d{1,2})\b", v)
    return m.group(1) if m else None


def _parse_panel(v: str) -> Optional[str]:
    v = v.lower()
    for p in _PANEL_ORDER:
        if p in v:
            return p
    return None


def _parse_vesa(v: str) -> Optional[str]:
    m = re.search(r"(\d{2,3})\s*(?:mm)?\s*x\s*(\d{2,3})", v.lower())
    return f"{m.group(1)}x{m.group(2)}" if m else None


# (regex over the canonical key, attribute name, value parser). First match wins
# per attribute, so more specific keys are listed first.
KEY_MAP: List[Tuple[re.Pattern, str, Callable[[str], Optional[str]]]] = [
    (re.compile(r"^(brand|brand name|manufacturer)$"), "brand", _parse_brand),
    (re.compile(r"^(screen size class|screen size|display size)$"), "size", _parse_size),
    (re.compile(r"refresh rate"), "refresh", _parse_refresh),
    (re.compile(r"^(vertical resolution|recommended resolution|maximum resolution|resolution|scan format)$"),
     "vres", _parse_vres),
    (re.compile(r"aspect ratio"), "aspect", _parse_aspect),
    (re.compile(r"^(hdmi inputs|number of hdmi ports|hdmi)$"), "hdmi", _parse_count),
    (re.compile(r"^(number of usb ports|usb)$"), "usb", _parse_count),
    (re.compile(r"^(tv type|display technology|backlight technology|led technology|product type)$"),
     "panel", _parse_panel),
    (re.compile(r"vesa"), "vesa", _parse_vesa),
]


def attributes_from_features(features: Dict[str, str]) -> Dict[str, str]:
    attrs: Dict[str, str] = {}
    for raw_key, raw_val in features.items():
        key = canonical_key(raw_key)
        for pattern, name, parser in KEY_MAP:
            if name in attrs or not pattern.search(key):
                continue
            val = parser(raw_val)
            if val:
                attrs[name] = val
                break
    return attrs


def attributes_from_title(title: str, brands: Set[str]) -> Dict[str, str]:
    t = clean_title(title)
    tokens = t.split()
    attrs: Dict[str, str] = {}
    brand = next((tok for tok in tokens if tok in brands), None)
    if brand:
        attrs["brand"] = brand
    m = re.search(r"(\d+(?:\.\d+)?)inch", t)
    if m and _parse_size(m.group(1)):
        attrs["size"] = _parse_size(m.group(1))
    m = re.search(r"(\d+)hz", t)
    if m:
        attrs["refresh"] = m.group(1)
    m = re.search(r"\b(480|720|1080|2160)[pi]\b", t)
    if m:
        attrs["vres"] = m.group(1)
    elif re.search(r"\b(4k|uhd)\b", t):
        attrs["vres"] = "2160"
    panel = _parse_panel(t)
    if panel:
        attrs["panel"] = panel
    return attrs


def build_brand_vocabulary(products: Iterable[Product]) -> Set[str]:
    """Brands seen in brand-like key-value pairs anywhere in the corpus (unsupervised)."""
    vocab = set()
    for p in products:
        b = attributes_from_features(p.features).get("brand")
        if b and len(b) > 1:
            vocab.add(b)
    return vocab


# --------------------------------------------------------------------------- #
# Model codes (used by the matcher only, not by LSH)
# --------------------------------------------------------------------------- #
_UNIT_SUFFIX = re.compile(r"(inch|hz|lb|p|i|w|kwh)$")


def code_tokens(title: str) -> FrozenSet[str]:
    """Alphanumeric title tokens that look like manufacturer codes."""
    out = set()
    for tok in normalise_units(title).split():
        tok = re.sub(r"[-/.()\[\],]", "", tok)
        if (len(tok) >= 5 and re.search(r"\d", tok) and re.search(r"[a-z]", tok)
                and not (re.fullmatch(r"\d+(\.\d+)?[a-z]+", tok) and _UNIT_SUFFIX.search(tok))):
            out.add(tok)
    return frozenset(out)


# --------------------------------------------------------------------------- #
# Per-product view
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ProductView:
    """Everything the pipeline is allowed to know about a product (no model ID)."""
    idx: int
    shop: str
    title: str
    attrs: Dict[str, str]
    title_tokens: FrozenSet[str]
    codes: FrozenSet[str]

    @property
    def brand(self) -> Optional[str]:
        return self.attrs.get("brand")

    @property
    def size(self) -> Optional[int]:
        s = self.attrs.get("size")
        return int(s) if s else None


def build_views(products: Sequence[Product], brands: Optional[Set[str]] = None) -> List[ProductView]:
    brands = brands if brands is not None else build_brand_vocabulary(products)
    views = []
    for p in products:
        attrs = attributes_from_title(p.title, brands)
        attrs.update(attributes_from_features(p.features))  # key-value pairs take precedence
        title = clean_title(p.title)
        views.append(ProductView(
            idx=p.idx, shop=p.shop, title=title, attrs=attrs,
            title_tokens=frozenset(title.split()), codes=code_tokens(p.title),
        ))
    return views


# --------------------------------------------------------------------------- #
# Token sets for MinHash
# --------------------------------------------------------------------------- #
# Words that name the product category, a technology or a marketing feature
# rather than a product. Removing them stops long titles from looking unlike
# short ones only because of boilerplate.
GENERIC_WORDS = frozenset("""
    hdtv tv tvs class diag diagonal led lcd plasma black model with and the series smart
    3d open box actual size electronics trumotion cinema refurbished hd full ultra slim
""".split())


def title_qgrams(view: ProductView, q: int = 5, strip_generic: bool = True) -> Set[str]:
    """Character q-grams within each title word; words of length <= q are kept whole.

    Q-grams never span a word boundary, so the length of a title adds tokens
    only in proportion to its distinct words.
    """
    words = [w for w in view.title.split() if not (strip_generic and w in GENERIC_WORDS)]
    if not words:
        words = view.title.split()
    grams: Set[str] = set()
    for w in words:
        grams |= {w} if len(w) <= q else {w[i:i + q] for i in range(len(w) - q + 1)}
    return grams


def attribute_tokens(view: ProductView) -> Set[str]:
    return {f"{k}={v}" for k, v in view.attrs.items()}


# MSMP+ baseline (Hartveld et al., CAiSE 2018, Sect. 3.1-3.2), reimplemented as published.
_MW_TITLE = re.compile(r"[a-zA-Z0-9]*(?:[0-9]+[^0-9, ]+|[^0-9, ]+[0-9]+)[a-zA-Z0-9]*")
_MW_VALUE = re.compile(r"^(\d+(?:\.\d+)?)(?:[a-zA-Z]+)?$")


def model_words_strong(view: ProductView, product: Product) -> Set[str]:
    """A stronger MSMP+-style baseline: title model words after OUR title cleaning,
    plus numeric parts of every value word (not only whole values).

    Not the published method: kept so that the comparison is also made against
    a baseline that does better than the reimplementation as published.
    """
    words = set(_MW_TITLE.findall(view.title))
    for v in product.features.values():
        for tok in normalise_units(v).split():
            m = _MW_VALUE.match(tok)
            if m:
                words.add(m.group(1))
    return words


def msmp_clean(text: str) -> str:
    """The paper's cleaning only: lower case and unify inch / hertz notations."""
    from .data import _HERTZ, _INCH
    return _HERTZ.sub(r"\1hz", _INCH.sub(r"\1inch", text.lower()))


def msmp_plus_model_words(products: Sequence[Product]) -> List[Set[str]]:
    """Binary-vector representation of MSMP+ (the paper's Algorithm 1).

    A product has title model word ``mw`` if ``mw`` occurs in its title OR in one
    of its key-value values; it has value model word ``mv`` (the numeric part of
    a whole value such as ``20.8lbs``) if one of its values yields ``mv``.
    The vocabulary of title model words is collected over ``products``.
    """
    titles = [set(_MW_TITLE.findall(msmp_clean(p.title))) for p in products]
    vocabulary = set().union(*titles)
    out = []
    for p, title_words in zip(products, titles):
        words = {f"t:{w}" for w in title_words}
        for raw in p.features.values():
            value = msmp_clean(raw).strip()
            words |= {f"t:{w}" for w in _MW_TITLE.findall(value) if w in vocabulary}
            m = _MW_VALUE.match(value)
            if m:
                words.add(f"v:{m.group(1)}")
        out.append(words)
    return out


def prune_frequent(token_sets: List[Set[str]], max_df: float) -> List[Set[str]]:
    """Drop tokens that occur in more than ``max_df`` of the products (stop-shingles).

    Uses only the products being deduplicated, so it is unsupervised.
    """
    if max_df >= 1.0:
        return token_sets
    df = Counter(t for s in token_sets for t in s)
    limit = max_df * len(token_sets)
    return [{t for t in s if df[t] <= limit} or s for s in token_sets]
