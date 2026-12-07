"""
audit.py  -  PART 5 (Owner: P4)
===============================
Job: keep a permanent record of every question (FR-08).

Each line of logs/audit.jsonl is one JSON record ("JSON Lines" format):
  - "query" records    : time, role, question, retrieved passages, answer,
                         citations, status, LLM model, search mode
  - "feedback" records : reviewer's thumbs up/down + comment for a query

Design choices:
  * APPEND-ONLY: we never edit or delete old lines. Feedback is added as a NEW
    line pointing to the query's id. This is how real audit trails work.
  * REPRODUCIBLE: we store chunk IDs, document versions and scores, so a reviewer
    can see exactly which passages produced the answer.
  * NO LEAKS (FR-07): if an answer used a RESTRICTED document, the log keeps the
    references (chunk IDs) but replaces the restricted text with [REDACTED].
"""

import json
import uuid
from datetime import datetime
from pathlib import Path

LOG_PATH = Path(__file__).resolve().parent / "logs" / "audit.jsonl"
REDACTED = "[REDACTED - restricted document]"


def _append(record: dict) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _is_restricted(chunk: dict) -> bool:
    return "all" not in chunk.get("access", "all").split(",")


def log_query(role: str, question: str, retrieval: dict, result: dict, model: str = "") -> str:
    """Save one question + everything used to answer it. Returns the record id."""
    hits = retrieval.get("hits", [])
    uses_restricted = any(_is_restricted(h) for h in hits)

    passages = [{
        "chunk_id": h["chunk_id"],
        "label": f"{h['title']} v{h['version']}, {h['section']}, p.{h['page']}",
        "score": h["score"],
        "text": REDACTED if _is_restricted(h) else h["text"],
    } for h in hits]

    record = {
        "type": "query",
        "id": uuid.uuid4().hex[:8],
        "time": datetime.now().isoformat(timespec="seconds"),
        "role": role,
        "question": question,
        "status": result["status"],
        "method": result["method"],
        "answer": REDACTED if uses_restricted and result["status"] == "answered" else result["answer"],
        "citations": [c["label"] for c in result["citations"]],
        "warnings": result.get("warnings", []),
        "note": result.get("note", ""),
        "evidence": retrieval.get("evidence"),
        "search_mode": retrieval.get("mode"),
        "model": model,
        "passages": passages,
    }
    _append(record)
    return record["id"]


def log_feedback(query_id: str, rating: str, comment: str = "", reviewer_role: str = "") -> None:
    """rating: 'up' or 'down'. Stored as a new line (append-only)."""
    _append({"type": "feedback", "query_id": query_id, "rating": rating,
             "comment": comment, "reviewer_role": reviewer_role,
             "time": datetime.now().isoformat(timespec="seconds")})


def read_log() -> list[dict]:
    """All query records, each with its latest feedback attached."""
    if not LOG_PATH.exists():
        return []
    queries, feedback = [], {}
    with LOG_PATH.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["type"] == "query":
                queries.append(rec)
            elif rec["type"] == "feedback":
                feedback[rec["query_id"]] = rec          # latest feedback wins
    for q in queries:
        fb = feedback.get(q["id"], {})
        q["feedback"] = fb.get("rating", "")
        q["feedback_comment"] = fb.get("comment", "")
    return queries


if __name__ == "__main__":
    rows = read_log()
    print(f"{len(rows)} logged questions in {LOG_PATH}")
    for r in rows[-5:]:
        print(f"  {r['time']}  {r['role']:<9} {r['status']:<11} {r['feedback'] or '-':<5} {r['question']}")
