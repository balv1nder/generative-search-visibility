"""Hand-made features for (query, source) pairs.

Ported from Ronita's ``ronita_geo_hypotheses.ipynb`` (cell B, feature part) so the
numbers match hers. Feature families follow the brief (relevance, length, position)
plus the GEO paper's content properties (numbers, quotations, reference phrases).

``source_char_limit`` decides which text the text features are computed on. It must
equal the limit the engine used when the labels were generated: features should
describe what the model actually read. Our own runs use no limit (None); Ronita's
runs cut each source to 2,500 characters.
"""
from __future__ import annotations

import math
import re
from typing import Mapping, Sequence

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .pairs import source_text

STOP_WORDS = frozenset(
    """a an the of to in on for and or is are was were be been being it its this that these those with as at by from
what which who whom whose why how when where do does did can could should would will shall may might i you he she we they
me my your our their his her them us not no yes if then than so such about into over under more most other some any all
there here also just only very""".split()
)

QUOTE_RE = re.compile(r"[\"“”]([^\"“”]{10,300})[\"“”]")
NUMBER_RE = re.compile(r"\b\d[\d,.]*\s?(%|percent|million|billion|thousand)?", re.I)
REFERENCE_PHRASE_RE = re.compile(
    r"according to|study|studies|survey|research|report(ed)?|journal|university|institute|\bet al\b",
    re.I,
)

# Features used by the models, in a fixed order. ``semantic_sim`` is added separately
# (it needs an embedding model; see the embeddings step).
TEXT_FEATURES = (
    "position",
    "query_overlap",
    "tfidf_sim",
    "log_words_full",
    "numbers_per100",
    "quotes_per100",
    "citephrases_per100",
)


def content_words(text: str) -> list[str]:
    """Lower-cased words longer than 2 letters, without stop-words."""
    return [word for word in re.findall(r"[a-z0-9]+", text.lower()) if len(word) > 2 and word not in STOP_WORDS]


def add_text_features(
    pairs: pd.DataFrame,
    rows: Sequence[Mapping[str, object]],
    source_char_limit: int | None = None,
) -> pd.DataFrame:
    """Return a copy of ``pairs`` with the TEXT_FEATURES columns (plus ``words_shown``).

    ``position`` is the source's slot in the prompt (1 = first). This equals ``source``
    for answers generated in the original order, which is all ``build_pairs`` uses by default.
    TF-IDF is fitted per query on that query's sources plus the query, because the
    sources compete with each other inside one query.
    """
    if source_char_limit is not None and source_char_limit < 1:
        raise ValueError("source_char_limit must be positive when provided")
    features: dict[tuple[int, int], dict[str, float]] = {}
    for row_idx in pairs["row_idx"].unique():
        row = rows[int(row_idx)]
        query = str(row["query"])
        full_texts = [source_text(source) for source in row["sources"]]  # type: ignore[union-attr]
        shown = [text[:source_char_limit] if source_char_limit is not None else text for text in full_texts]
        query_words = set(content_words(query))
        tfidf = TfidfVectorizer(stop_words="english").fit(shown + [query])
        similarities = cosine_similarity(tfidf.transform([query]), tfidf.transform(shown))[0]
        for index, text in enumerate(shown):
            word_count = max(len(re.findall(r"\w+", text)), 1)
            features[(int(row_idx), index + 1)] = {
                "position": float(index + 1),
                "query_overlap": len(query_words & set(content_words(text))) / max(len(query_words), 1),
                "tfidf_sim": float(similarities[index]),
                "log_words_full": math.log1p(len(full_texts[index].split())),
                "words_shown": float(word_count),
                "numbers_per100": 100 * len(NUMBER_RE.findall(text)) / word_count,
                "quotes_per100": 100 * len(QUOTE_RE.findall(text)) / word_count,
                "citephrases_per100": 100 * len(REFERENCE_PHRASE_RE.findall(text)) / word_count,
            }
    extra = pd.DataFrame.from_records(
        [features[(int(r), int(s))] for r, s in zip(pairs["row_idx"], pairs["source"])],
        index=pairs.index,
    )
    return pd.concat([pairs, extra], axis=1)
