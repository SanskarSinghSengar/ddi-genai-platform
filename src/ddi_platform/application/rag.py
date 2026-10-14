"""Local, target-free pharmacology evidence ingestion and hybrid retrieval."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from ddi_platform.application.catalog import DRUG_TEXT_FIELDS, DrugCatalog, DrugProfile

_CITATION_RE = re.compile(r"\[([^\]]{1,80})\]")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class EvidenceChunk:
    doc_id: str
    source: str
    drug_id: str
    title: str
    section: str
    identifier: str | None
    source_references: tuple[str, ...]
    text: str

    def as_dict(self, score: float, drug_match: float) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id, "source": self.source, "drug_names": [],
            "drug_ids": [self.drug_id], "section": self.section, "title": self.title,
            "publication_date": None, "url_or_identifier": self.identifier,
            "source_references": list(self.source_references), "text": self.text,
            "retrieval_score": float(score), "drug_match_score": float(drug_match),
            "pair_match_score": 0.0,
        }


def _chunk_text(profile: DrugProfile, field: str, text: str, max_chars: int = 1100) -> list[EvidenceChunk]:
    sentences = [sentence.strip() for sentence in _SENTENCE_RE.split(text.strip()) if sentence.strip()]
    groups: list[str] = []
    current = ""
    for sentence in sentences:
        while len(sentence) > max_chars:
            if current:
                groups.append(current)
                current = ""
            groups.append(sentence[:max_chars])
            sentence = sentence[max_chars:]
        if current and len(current) + len(sentence) + 1 > max_chars:
            groups.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        groups.append(current)
    chunks = []
    for index, chunk in enumerate(groups):
        references = tuple(sorted(set(_CITATION_RE.findall(chunk))))
        text_without_refs = _CITATION_RE.sub("", chunk).strip()
        if len(text_without_refs) < 20:
            continue
        identifier = profile.source_pair_id
        digest = hashlib.sha256(f"{profile.drug_id}|{field}|{index}|{chunk}".encode()).hexdigest()[:14]
        chunks.append(EvidenceChunk(
            doc_id=f"evidence-{digest}", source="Deep-Pharma supplied dataset",
            drug_id=profile.drug_id, title=f"{profile.drug_id}: {field.replace('_', ' ')}",
            section=field.replace("_", " "),
            identifier=f"Pair_ID={identifier}" if identifier else None,
            source_references=references, text=text_without_refs,
        ))
    return chunks


def ingest_catalog(catalog: DrugCatalog) -> list[EvidenceChunk]:
    """Chunk pharmacology fields only; target labels are never read or indexed."""
    documents: list[EvidenceChunk] = []
    for profile in catalog.by_smiles.values():
        for field in DRUG_TEXT_FIELDS:
            text = profile.fields.get(field)
            if text and text.strip():
                documents.extend(_chunk_text(profile, field, text))
    return documents


class EvidenceIndex:
    def __init__(self, chunks: Sequence[EvidenceChunk]) -> None:
        self.chunks = list(chunks)
        if self.chunks:
            self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=30000, sublinear_tf=True)
            self.matrix = self.vectorizer.fit_transform([chunk.text for chunk in self.chunks])
            analyzer = self.vectorizer.build_analyzer()
            self._tokens = [analyzer(chunk.text) for chunk in self.chunks]
            self._counts = [Counter(tokens) for tokens in self._tokens]
            document_frequency: Counter[str] = Counter()
            for counts in self._counts:
                document_frequency.update(counts.keys())
            self._document_frequency = document_frequency
            self._average_length = sum(map(len, self._tokens)) / len(self._tokens)
        else:
            self.vectorizer, self.matrix = None, None

    def search(self, drug_ids: Sequence[str], query: str, limit: int = 6) -> list[dict[str, Any]]:
        if not self.chunks or self.vectorizer is None or self.matrix is None or not query.strip():
            return []
        allowed = set(drug_ids)
        candidates = [i for i, chunk in enumerate(self.chunks) if chunk.drug_id in allowed]
        if not candidates:
            return []
        query_vector = self.vectorizer.transform([query])
        cosine = (self.matrix @ query_vector.T).toarray().ravel()
        query_tokens = self.vectorizer.build_analyzer()(query)
        n_docs = max(1, len(self.chunks))
        k1, b = 1.5, 0.75
        lexical_scores: dict[int, float] = {}
        for index in candidates:
            count, length = self._counts[index], len(self._tokens[index])
            score = 0.0
            for token in query_tokens:
                frequency = count.get(token, 0)
                if not frequency:
                    continue
                df = self._document_frequency.get(token, 0)
                inverse = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
                denominator = frequency + k1 * (1 - b + b * length / max(self._average_length, 1))
                score += inverse * frequency * (k1 + 1) / denominator
            lexical_scores[index] = score
        vector_rank = {index: rank for rank, index in enumerate(sorted(candidates, key=lambda i: float(cosine[i]), reverse=True), start=1)}
        lexical_rank = {index: rank for rank, index in enumerate(sorted(candidates, key=lambda i: lexical_scores[i], reverse=True), start=1)}
        scored: list[tuple[float, int, float]] = []
        for index in candidates:
            if float(cosine[index]) <= 0.0 and lexical_scores[index] <= 0.0:
                continue
            # Reciprocal-rank fusion of TF-IDF vector and BM25 lexical rankings.
            score = 0.5 / (60 + vector_rank[index]) + 0.5 / (60 + lexical_rank[index])
            if score >= 0.015:
                scored.append((score, index, 1.0))
        scored.sort(key=lambda item: item[0], reverse=True)
        # Diversity: at most two chunks per drug in the returned context.
        results: list[dict[str, Any]] = []
        per_drug: dict[str, int] = {}
        for score, index, match in scored:
            chunk = self.chunks[index]
            if per_drug.get(chunk.drug_id, 0) >= 2:
                continue
            per_drug[chunk.drug_id] = per_drug.get(chunk.drug_id, 0) + 1
            results.append(chunk.as_dict(score, match))
            if len(results) >= limit:
                break
        return results

    def get(self, doc_id: str) -> dict[str, Any] | None:
        for chunk in self.chunks:
            if chunk.doc_id == doc_id:
                return chunk.as_dict(0.0, 0.0)
        return None

    def save(self, directory: str | Path) -> None:
        """Persist human-readable chunk metadata and lexical vector index artifacts."""
        destination = Path(directory)
        expected = ("chunks.jsonl", "tfidf_vectors.npz", "vectorizer.pkl", "metadata.json")
        if destination.exists() and any((destination / name).exists() for name in expected):
            raise FileExistsError(f"Refusing to overwrite existing RAG index: {destination}")
        destination.mkdir(parents=True, exist_ok=True)
        if not self.chunks or self.vectorizer is None or self.matrix is None:
            raise ValueError("Cannot save an empty evidence index")
        import pickle
        from scipy.sparse import save_npz
        with (destination / "chunks.jsonl").open("w", encoding="utf-8") as handle:
            for chunk in self.chunks:
                handle.write(json.dumps(chunk.__dict__, ensure_ascii=False) + "\n")
        save_npz(destination / "tfidf_vectors.npz", self.matrix)
        with (destination / "vectorizer.pkl").open("wb") as handle:
            pickle.dump(self.vectorizer, handle, protocol=pickle.HIGHEST_PROTOCOL)
        (destination / "metadata.json").write_text(json.dumps({
            "source": "training CSV pharmacology text only", "documents": len(self.chunks),
            "embedding_method": "TF-IDF lexical vectors (not biomedical semantic embeddings)",
            "labels_indexed": False,
        }, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> "EvidenceIndex":
        import pickle
        from scipy.sparse import load_npz
        source = Path(directory)
        chunks = [EvidenceChunk(**json.loads(line)) for line in (source / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if line]
        index = cls.__new__(cls)
        index.chunks = chunks
        with (source / "vectorizer.pkl").open("rb") as handle:
            index.vectorizer = pickle.load(handle)
        index.matrix = load_npz(source / "tfidf_vectors.npz")
        analyzer = index.vectorizer.build_analyzer()
        index._tokens = [analyzer(chunk.text) for chunk in chunks]
        index._counts = [Counter(tokens) for tokens in index._tokens]
        index._document_frequency = Counter()
        for counts in index._counts:
            index._document_frequency.update(counts.keys())
        index._average_length = sum(map(len, index._tokens)) / max(1, len(index._tokens))
        return index


def build_evidence_index(train_csv: str | Path) -> EvidenceIndex:
    return EvidenceIndex(ingest_catalog(DrugCatalog(train_csv)))
