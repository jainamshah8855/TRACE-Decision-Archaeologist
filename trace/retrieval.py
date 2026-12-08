"""Hybrid retrieval: dense semantic search + BM25 keyword search."""
from pathlib import Path
import json
import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

class HybridIndex:
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.records = []
        self.index = None
        self.bm25 = None

    def build(self, records):
        self.records = [r for r in records if "text" in r]
        if not self.records:
            self.index = None
            self.bm25 = None
            return
        texts = [r["text"] for r in self.records]
        vectors = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        vectors = np.asarray(vectors, dtype="float32")
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.bm25 = BM25Okapi([t.lower().split() for t in texts])

    def search(self, query, top_k=8, dense_weight=0.6):
        if not self.records:
            return []
        qvec = self.model.encode([query], normalize_embeddings=True)
        scores, ids = self.index.search(np.asarray(qvec, dtype="float32"), min(top_k * 3, len(self.records)))
        dense_rank = {int(idx): rank for rank, idx in enumerate(ids[0]) if idx >= 0}
        bm_scores = self.bm25.get_scores(query.lower().split())
        bm_order = np.argsort(bm_scores)[::-1][: min(top_k * 3, len(self.records))]
        bm_rank = {int(idx): rank for rank, idx in enumerate(bm_order)}
        candidates = set(dense_rank) | set(bm_rank)
        # Reciprocal-rank fusion is robust to incomparable dense/BM25 score scales.
        fused = {}
        for idx in candidates:
            fused[idx] = dense_weight / (60 + dense_rank.get(idx, 10_000)) + (1-dense_weight) / (60 + bm_rank.get(idx, 10_000))
        ranked = sorted(candidates, key=lambda idx: fused[idx], reverse=True)[:top_k]
        results = []
        for idx in ranked:
            item = dict(self.records[idx])
            item["score"] = round(float(fused[idx]), 5)
            item["citation"] = f"[S{len(results)+1}]"
            results.append(item)
        return results

    def save(self, folder="data/index"):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        if self.index is not None:
            faiss.write_index(self.index, str(folder / "dense.faiss"))
        (folder / "records.json").write_text(json.dumps(self.records, indent=2), encoding="utf-8")

    def load(self, folder="data/index"):
        folder = Path(folder)
        records_path, index_path = folder / "records.json", folder / "dense.faiss"
        if not records_path.exists() or not index_path.exists():
            return False
        self.records = json.loads(records_path.read_text(encoding="utf-8"))
        self.index = faiss.read_index(str(index_path))
        self.bm25 = BM25Okapi([r["text"].lower().split() for r in self.records])
        return True
