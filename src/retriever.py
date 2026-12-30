"""Hybrid retrieval: NumPy cosine for meaning, BM25 for exact keywords."""

import json
import re
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from rank_bm25 import BM25Okapi

from src.ingestion import PROJECT_ROOT, build_chunks

load_dotenv(PROJECT_ROOT / ".env")

INDEX_DIR = PROJECT_ROOT / "data" / "index"
EMBEDDING_MODEL = "gemini-embedding-001"


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class HybridRetriever:
    def __init__(self) -> None:
        self.embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
        self.chunks, self.vectors = self._load_or_build_index()
        self.bm25 = BM25Okapi([tokenize(c.page_content) for c in self.chunks])

    def _load_or_build_index(self) -> tuple[list[Document], np.ndarray]:
        vectors_file = INDEX_DIR / "embeddings.npy"
        chunks_file = INDEX_DIR / "chunks.json"
        if vectors_file.exists() and chunks_file.exists():
            vectors = np.load(vectors_file)
            raw = json.loads(chunks_file.read_text(encoding="utf-8"))
            chunks = [
                Document(page_content=r["text"], metadata=r["metadata"]) for r in raw
            ]
            print(f"Saved index loaded: {len(chunks)} chunks")
            return chunks, vectors

        pages, chunks = build_chunks()
        print(f"TOTAL PAGES: {len(pages)}")
        print(f"TOTAL CHUNKS: {len(chunks)}")
        print("Building embeddings in batches of 80 to respect the free tier limit.")
        print("First run can take about 5 to 6 minutes. Do not close the terminal.")

        all_vectors = []
        batch_size = 80
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            all_vectors.extend(
                self.embeddings.embed_documents([c.page_content for c in batch])
            )
            done = min(start + batch_size, len(chunks))
            print(f"  Embedded {done}/{len(chunks)} chunks")
            if done < len(chunks):
                print("  Waiting 65 seconds for the quota window...")
                time.sleep(65)

        vectors = np.array(all_vectors, dtype=np.float32)
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        np.save(vectors_file, vectors)
        chunks_file.write_text(
            json.dumps(
                [{"text": c.page_content, "metadata": c.metadata} for c in chunks],
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print("Index saved. Next runs will load it directly.")
        return chunks, vectors

    def search(self, query: str, k: int = 4) -> list[Document]:
        query_vector = np.array(
            self.embeddings.embed_query(query), dtype=np.float32
        )
        norms = np.linalg.norm(self.vectors, axis=1) * np.linalg.norm(query_vector)
        cosine_scores = (self.vectors @ query_vector) / np.maximum(norms, 1e-9)
        semantic_ranking = np.argsort(cosine_scores)[::-1][:10]

        bm25_scores = self.bm25.get_scores(tokenize(query))
        keyword_ranking = np.argsort(bm25_scores)[::-1][:10]

        fused: dict[int, float] = {}
        for ranking in (semantic_ranking, keyword_ranking):
            for rank, idx in enumerate(ranking):
                fused[int(idx)] = fused.get(int(idx), 0) + 1 / (60 + rank + 1)

        best = sorted(fused, key=fused.get, reverse=True)[:k]
        return [self.chunks[i] for i in best]
