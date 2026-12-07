"""
retriever.py  -  PART 3 (Owner: P2)
===================================
Job: given a question + the user's role, find the most relevant chunks.

Covers:
  FR-02 Indexing / retrieval  -> hybrid search (meaning + keywords)
  FR-04 Version awareness     -> prefer current versions, flag old/unknown ones
  FR-07 Access controls       -> restricted chunks are removed BEFORE searching

How the search works (HYBRID retrieval):
  1. Semantic search: each chunk is turned into a vector of 384 numbers
     (an "embedding") by the all-MiniLM-L6-v2 model. Texts with similar MEANING
     get similar vectors. We compare vectors with cosine similarity (0..1).
  2. Keyword search (BM25): classic search-engine scoring that rewards exact
     word matches like "INR 500", "VPN", "USB".
  3. Final score = 0.7 * semantic + 0.3 * keyword.
If the embedding model cannot be downloaded (no internet), the system still
works using keyword search only.
"""

import os
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

# ---------------------------------------------------------------------------
# Settings (tune these during evaluation)
# ---------------------------------------------------------------------------
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_CACHE = Path(__file__).resolve().parent / "index" / "models"
SEMANTIC_WEIGHT = 0.7          # share of the final score from meaning
KEYWORD_WEIGHT = 0.3           # share of the final score from exact words
# Evidence check (measured on 25 test questions - see README):
#   strong if semantic >= STRONG_SEMANTIC
#   or if semantic >= MIN_SEMANTIC AND >= MIN_KEYWORD_OVERLAP of the question's
#   important words appear in the passage
STRONG_SEMANTIC = 0.50
MIN_SEMANTIC = 0.25
MIN_KEYWORD_OVERLAP = 0.5
NOT_CURRENT_PENALTY = 0.85     # superseded / draft / unknown docs rank a bit lower
RELATIVE_CUTOFF = 0.6          # drop hits scoring below 60% of the best hit
ROLES = ["employee", "hr", "auditor"]

STOPWORDS = set("""a an the is are was were be been do does did to of in on for
with by at from and or not no can could should would will shall may might must
i my me we our you your it its this that these those what when where which who
how why there any all if as about into than then so get gets have has had
use using need much many long often soon happen happens allowed""".split())


# ---------------------------------------------------------------------------
# Small helper functions
# ---------------------------------------------------------------------------
def tokenize(text: str) -> list[str]:
    """Lowercase, keep letters/numbers, drop very common words, crude plural strip."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for w in words:
        if w in STOPWORDS:
            continue
        if len(w) > 4 and w.endswith("s"):   # "claims" -> "claim"
            w = w[:-1]
        out.append(w)
    return out


def can_access(chunk: dict, role: str) -> bool:
    """FR-07: 'all' = everyone; otherwise the role must be in the access list."""
    allowed = chunk["access"].split(",")
    return "all" in allowed or role.lower() in allowed


def section_number(section: str) -> str:
    """'Section 4: Claims' -> '4' (used to match the same clause across versions)."""
    m = re.search(r"\d+", section)
    return m.group() if m else section


def embedding_text(chunk: dict) -> str:
    """What we embed: title + section heading + text (headings add useful context)."""
    return f"{chunk['title']}. {chunk['section']}. {chunk['text']}"


# ---------------------------------------------------------------------------
# The Retriever
# ---------------------------------------------------------------------------
class Retriever:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        texts = [embedding_text(c) for c in chunks]

        # Keyword index (BM25)
        self.chunk_tokens = [tokenize(t) for t in texts]
        self.bm25 = BM25Okapi(self.chunk_tokens)

        # Semantic index (embeddings). If the model can't load, fall back.
        self.model = None
        self.vectors = None
        self.mode = "keyword only"
        try:
            from fastembed import TextEmbedding
            local_path = os.getenv("POLICYLENS_MODEL_PATH")  # optional offline copy
            if local_path:
                self.model = TextEmbedding(EMBED_MODEL, specific_model_path=local_path)
            else:
                self.model = TextEmbedding(EMBED_MODEL, cache_dir=str(MODEL_CACHE))
            self.vectors = np.array(list(self.model.embed(texts)))
            self.mode = "hybrid (semantic + keyword)"
        except Exception as error:
            print(f"[retriever] Embedding model unavailable, using keyword search only: {error}")

        # Remember the newest approved version of every document ID (for FR-04)
        self.current_version = {}
        for c in chunks:
            if c["status"].lower() == "approved":
                self.current_version[c["doc_id"]] = c["version"]

    # ---------------------------------------------------------------------
    def _scores(self, question: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (semantic, keyword, overlap) scores for EVERY chunk."""
        q_tokens = tokenize(question)

        # Keyword score: BM25, scaled to 0..1 by the best score
        bm25 = np.array(self.bm25.get_scores(q_tokens)) if q_tokens else np.zeros(len(self.chunks))
        keyword = bm25 / bm25.max() if bm25.max() > 0 else bm25

        # Overlap: share of the question's important words found in the chunk
        q_set = set(q_tokens)
        overlap = np.array([len(q_set & set(t)) / len(q_set) if q_set else 0.0
                            for t in self.chunk_tokens])

        # Semantic score: cosine similarity (vectors are already unit length)
        if self.vectors is not None:
            q_vec = np.array(list(self.model.embed([question])))[0]
            semantic = np.clip(self.vectors @ q_vec, 0, 1)
        else:
            semantic = np.zeros(len(self.chunks))
        return semantic, keyword, overlap

    # ---------------------------------------------------------------------
    def version_flags(self, chunk: dict) -> list[str]:
        """FR-04: warnings attached to a chunk about its version."""
        flags = []
        status = chunk["status"].lower()
        if status == "superseded":
            newer = self.current_version.get(chunk["doc_id"])
            flags.append(f"OUTDATED: {chunk['title']} v{chunk['version']} is superseded"
                         + (f" by v{newer}" if newer else ""))
        elif status not in ("approved",):
            flags.append(f"NOT APPROVED: status is '{chunk['status']}'")
        if chunk["version"] == "unknown":
            flags.append("UNKNOWN VERSION: this document has no version or effective date")
        return flags

    # ---------------------------------------------------------------------
    def search(self, question: str, role: str = "employee", k: int = 4) -> dict:
        """Main function. Returns a dict:
        {
          "hits":     top-k chunks (copies) with "score", "semantic", "keyword",
                      "overlap", "flags"  (weak hits below 60% of the best are dropped),
          "evidence": "strong" or "weak",
          "warnings": list of version/conflict warnings for the user,
          "restricted_match": True if a document the user CAN'T see matched better,
          "mode":     "hybrid (semantic + keyword)" or "keyword only",
        }"""
        semantic, keyword, overlap = self._scores(question)
        if self.vectors is not None:
            final = SEMANTIC_WEIGHT * semantic + KEYWORD_WEIGHT * keyword
        else:
            final = keyword * overlap  # keyword-only mode

        # Prefer current approved versions: anything else ranks a little lower
        for i, c in enumerate(self.chunks):
            if c["status"].lower() != "approved":
                final[i] *= NOT_CURRENT_PENALTY

        # FR-07: split into allowed / blocked BEFORE ranking.
        allowed = [i for i, c in enumerate(self.chunks) if can_access(c, role)]
        blocked = [i for i, c in enumerate(self.chunks) if not can_access(c, role)]

        ranked = sorted(allowed, key=lambda i: final[i], reverse=True)[:k]
        # Keep only hits that are reasonably close to the best one
        if ranked:
            top = final[ranked[0]]
            ranked = [i for i in ranked if final[i] >= RELATIVE_CUTOFF * top]
        hits = []
        for i in ranked:
            hit = dict(self.chunks[i])
            hit.update(score=round(float(final[i]), 3),
                       semantic=round(float(semantic[i]), 3),
                       keyword=round(float(keyword[i]), 3),
                       overlap=round(float(overlap[i]), 3),
                       flags=self.version_flags(self.chunks[i]))
            hits.append(hit)

        # Evidence check: is the best match good enough to answer from?
        if not hits:
            evidence = "weak"
        elif self.vectors is not None:
            sem, ov = hits[0]["semantic"], hits[0]["overlap"]
            strong = sem >= STRONG_SEMANTIC or (sem >= MIN_SEMANTIC and ov >= MIN_KEYWORD_OVERLAP)
            evidence = "strong" if strong else "weak"
        else:
            evidence = "strong" if hits[0]["overlap"] >= MIN_KEYWORD_OVERLAP else "weak"

        # Did a restricted document match better than anything the user can see?
        # (We only say THAT it exists - never what it says.)
        best_allowed = max((final[i] for i in allowed), default=0)
        best_blocked = max((final[i] for i in blocked), default=0)
        restricted_match = bool(blocked) and best_blocked > best_allowed

        # Collect warnings + detect version conflicts (same clause, different versions)
        warnings = []
        if evidence == "weak":       # no point warning about passages we won't use
            hits_for_warnings = []
        else:
            hits_for_warnings = hits
        for h in hits_for_warnings:
            for f in h["flags"]:
                if f not in warnings:
                    warnings.append(f)
        seen = {}
        for h in hits_for_warnings:
            key = (h["doc_id"], section_number(h["section"]))
            if key in seen and seen[key] != h["version"]:
                warnings.append(f"CONFLICT: {h['title']} {h['section'].split(':')[0]} differs "
                                f"between v{seen[key]} and v{h['version']}; "
                                f"v{self.current_version.get(h['doc_id'], '?')} is current")
            seen.setdefault(key, h["version"])

        return {"hits": hits, "evidence": evidence, "warnings": warnings,
                "restricted_match": restricted_match, "mode": self.mode}

    # ---------------------------------------------------------------------
    def get_versions(self, doc_id: str) -> list[str]:
        """All versions available for a document ID (used by the Compare feature)."""
        return sorted({c["version"] for c in self.chunks if c["doc_id"] == doc_id})


# ---------------------------------------------------------------------------
# Run this file directly to test it:  python retriever.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from ingest import load_documents

    retriever = Retriever(load_documents())
    print(f"Search mode: {retriever.mode}\n")

    tests = [
        ("When must travel expense claims be submitted?", "employee"),
        ("How long should my password be?", "employee"),
        ("Are exceptions automatically approved?", "employee"),
        ("What is the salary range for band L2?", "employee"),
        ("What is the salary range for band L2?", "hr"),
    ]
    for question, role in tests:
        result = retriever.search(question, role)
        print(f"Q: {question}   [role={role}]")
        print(f"   evidence={result['evidence']}   restricted_match={result['restricted_match']}")
        for h in result["hits"][:2]:
            print(f"   {h['score']:.3f} (sem {h['semantic']:.2f}, kw {h['keyword']:.2f})  "
                  f"{h['source_file']} | {h['section']} | p.{h['page']}")
        for w in result["warnings"]:
            print(f"   ! {w}")
        print()
