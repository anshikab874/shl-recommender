"""
catalog.py — loads and indexes the SHL product catalog for retrieval.

Strategy: lightweight TF-IDF + cosine similarity (no external vector DB needed).
This keeps cold-start fast, zero extra dependencies, and is fully deterministic.
For larger catalogs a FAISS/Chroma layer could be swapped in with the same interface.
"""

import json
import re
import math
import os
from pathlib import Path
from collections import defaultdict
from typing import List, Dict, Any, Tuple, Optional

# ── Test-type abbreviation map ─────────────────────────────────────────────────
KEY_TO_CODE = {
    "Knowledge & Skills":           "K",
    "Personality & Behavior":       "P",
    "Ability & Aptitude":           "A",
    "Biodata & Situational Judgment": "B",
    "Simulations":                  "S",
    "Competencies":                 "C",
    "Development & 360":            "D",
    "Assessment Exercises":         "E",
}


def _clean_json(path: str) -> str:
    """Strip literal newlines embedded inside JSON string values."""
    with open(path, "rb") as f:
        raw = f.read().decode("utf-8", errors="replace")
    # Replace newlines that are NOT structural JSON line-breaks
    return re.sub(r'\n(?!\s*["\[\]{},]|\s*\]|\s*\})', ' ', raw)


def _derive_test_type(keys: List[str]) -> str:
    codes = [KEY_TO_CODE.get(k, "?") for k in keys if k in KEY_TO_CODE]
    return ", ".join(sorted(set(codes))) if codes else "?"


def _build_search_text(item: Dict) -> str:
    """Concatenate all searchable fields into a single string."""
    parts = [
        item.get("name", ""),
        item.get("description", ""),
        " ".join(item.get("keys", [])),
        " ".join(item.get("job_levels", [])),
        " ".join(item.get("languages", [])),
        item.get("duration", ""),
    ]
    return " ".join(p for p in parts if p).lower()


# ── TF-IDF retriever ──────────────────────────────────────────────────────────

def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class TFIDFIndex:
    def __init__(self, docs: List[str]):
        self.N = len(docs)
        # Build inverted index: term -> {doc_id: tf}
        self.inv: Dict[str, Dict[int, float]] = defaultdict(dict)
        self.doc_norms: Dict[int, float] = {}
        for doc_id, text in enumerate(docs):
            tokens = _tokenize(text)
            if not tokens:
                continue
            tf_raw: Dict[str, int] = defaultdict(int)
            for t in tokens:
                tf_raw[t] += 1
            total = len(tokens)
            for t, cnt in tf_raw.items():
                self.inv[t][doc_id] = cnt / total
        # IDF
        self.idf: Dict[str, float] = {}
        for term, postings in self.inv.items():
            df = len(postings)
            self.idf[term] = math.log((self.N + 1) / (df + 1)) + 1
        # Precompute doc norms
        for doc_id in range(self.N):
            norm_sq = 0.0
            for term, postings in self.inv.items():
                if doc_id in postings:
                    tfidf = postings[doc_id] * self.idf.get(term, 1)
                    norm_sq += tfidf ** 2
            self.doc_norms[doc_id] = math.sqrt(norm_sq) if norm_sq else 1.0

    def query(self, q: str, top_k: int = 15) -> List[Tuple[int, float]]:
        tokens = _tokenize(q)
        if not tokens:
            return []
        scores: Dict[int, float] = defaultdict(float)
        q_tf: Dict[str, float] = defaultdict(float)
        for t in tokens:
            q_tf[t] += 1.0 / len(tokens)
        q_norm_sq = 0.0
        for term, qtf in q_tf.items():
            idf = self.idf.get(term, math.log((self.N + 1) / 1) + 1)
            q_tfidf = qtf * idf
            q_norm_sq += q_tfidf ** 2
            for doc_id, dtf in self.inv.get(term, {}).items():
                scores[doc_id] += q_tfidf * dtf * idf
        q_norm = math.sqrt(q_norm_sq) if q_norm_sq else 1.0
        # Normalize
        ranked = [
            (doc_id, sc / (q_norm * self.doc_norms.get(doc_id, 1.0)))
            for doc_id, sc in scores.items()
        ]
        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked[:top_k]


class SHLCatalog:
    """Loaded once at startup; thread-safe reads only."""

    def __init__(self, json_path: str = None):
        if json_path is None:
            # Try multiple locations (local dev vs Docker)
            candidates = [
                Path(__file__).parent / "shl_product_catalog.json",
                Path("/app/shl_product_catalog.json"),
                Path("shl_product_catalog.json"),
            ]
            json_path = next((str(p) for p in candidates if p.exists()), None)
            if json_path is None:
                raise FileNotFoundError("shl_product_catalog.json not found")

        raw = _clean_json(json_path)
        raw_items: List[Dict] = json.loads(raw)

        self.items: List[Dict] = []
        for item in raw_items:
            if item.get("status") != "ok":
                continue
            enriched = dict(item)
            enriched["test_type"] = _derive_test_type(item.get("keys", []))
            enriched["search_text"] = _build_search_text(item)
            self.items.append(enriched)

        # Build lookup by entity_id and by name (lowercase)
        self.by_id: Dict[str, Dict] = {i["entity_id"]: i for i in self.items}
        self.by_name: Dict[str, Dict] = {i["name"].lower(): i for i in self.items}

        # TF-IDF index over search_text
        self._index = TFIDFIndex([i["search_text"] for i in self.items])

    # ── Public API ─────────────────────────────────────────────────────────────

    def search(self, query: str, top_k: int = 15) -> List[Dict]:
        """Return up to top_k catalog items ranked by relevance to query."""
        hits = self._index.query(query, top_k=top_k)
        return [self.items[doc_id] for doc_id, _score in hits]

    def get_by_name(self, name: str) -> Optional[Dict]:
        return self.by_name.get(name.lower())

    def get_all(self) -> List[Dict]:
        return self.items

    def format_for_prompt(self, items: List[Dict]) -> str:
        """Render a list of catalog items as a compact context block for the LLM."""
        lines = []
        for item in items:
            lines.append(
                f"NAME: {item['name']}\n"
                f"URL: {item['link']}\n"
                f"TEST_TYPE: {item['test_type']}\n"
                f"KEYS: {', '.join(item.get('keys', []))}\n"
                f"JOB_LEVELS: {', '.join(item.get('job_levels', []))}\n"
                f"DURATION: {item.get('duration', 'N/A')}\n"
                f"LANGUAGES: {', '.join(item.get('languages', []))}\n"
                f"REMOTE: {item.get('remote', 'N/A')} | ADAPTIVE: {item.get('adaptive', 'N/A')}\n"
                f"DESCRIPTION: {item.get('description', '')}\n"
            )
        return "\n---\n".join(lines)

    def to_recommendation(self, item: Dict) -> Dict:
        return {
            "name": item["name"],
            "url": item["link"],
            "test_type": item["test_type"],
        }



