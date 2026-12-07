"""
evaluate.py  -  PART 7 (Owner: P4)
==================================
Job: PROVE with numbers how good PolicyLens is (FR-09).

Run:
    python evaluate.py            # full system (retrieval + LLM)
    python evaluate.py --no-llm   # retrieval + extractive answers only

Test set: eval/test_questions.json (26 labelled questions)
  - 19 "answerable"   : we know which file + section holds the answer,
                         and which key facts (numbers/words) the answer must contain
  -  5 "unanswerable" : nothing in the documents answers them -> must abstain
  -  2 "restricted"   : the answer is in the HR document, asked by an employee
                         -> must refuse and must NOT leak the content
  + 1 comparison test : Travel Policy v1.0 vs v2.0 must show Section 4 '30' -> '15'

Metrics (what the problem statement asks for):
  Retrieval hit@1         : the correct section is the TOP retrieved passage
  Retrieval hit@k         : the correct section is anywhere in the retrieved passages
  Citation correctness    : the answer cites the correct document + section
  Grounded answer accuracy: answered, correct citation, and contains the expected facts
  Abstention accuracy     : unanswerable/restricted questions were correctly refused
  False abstention rate   : answerable questions that were wrongly refused
  Restricted leakage      : restricted content shown to an unauthorized role (must be 0)

Outputs:
  eval/results.json  -> read by the Metrics tab in the app
  eval/report.md     -> the evaluation report for the submission
"""

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

if "--no-llm" in sys.argv:              # must be set BEFORE importing generator
    os.environ["LLM_PROVIDER"] = "none"

from generator import (answer_question, compare_versions, llm_available,  # noqa: E402
                       llm_settings, words_to_digits)
from ingest import load_documents  # noqa: E402
from retriever import Retriever  # noqa: E402

BASE = Path(__file__).resolve().parent
TESTS_PATH = BASE / "eval" / "test_questions.json"
RESULTS_PATH = BASE / "eval" / "results.json"
REPORT_PATH = BASE / "eval" / "report.md"
DELAY_SECONDS = 2.0 if "--no-llm" not in sys.argv else 0.0   # stay under free API rate limits


def normalize(text: str) -> str:
    """Lowercase, 'two' -> '2', and remove commas so '1,500' matches '1500'."""
    return words_to_digits(text).lower().replace(",", "")


def section_matches(item: dict, source_file: str, section: str) -> bool:
    return source_file == item["expected_source"] and section.startswith(item["expected_section"])


def percent(numerator: int, denominator: int) -> str:
    return f"{100 * numerator / denominator:.0f}%" if denominator else "-"


def evaluate_one(item: dict, retriever: Retriever) -> dict:
    start = time.time()
    retrieval = retriever.search(item["question"], item["role"])
    result = answer_question(item["question"], retrieval)
    seconds = round(time.time() - start, 2)
    hits = retrieval["hits"]

    row = {"id": item["id"], "type": item["type"], "role": item["role"],
           "question": item["question"], "status": result["status"],
           "method": result["method"], "seconds": seconds,
           "answer": result["answer"][:160],
           "note": result.get("note", ""),
           "raw_llm": result.get("raw_llm", "")[:300]}

    if item["type"] == "answerable":
        row["hit@1"] = bool(hits) and section_matches(item, hits[0]["source_file"], hits[0]["section"])
        row["hit@k"] = any(section_matches(item, h["source_file"], h["section"]) for h in hits)
        row["citation_ok"] = any(section_matches(item, c["source_file"], c["section"])
                                 for c in result["citations"])
        answer = normalize(result["answer"])
        row["facts_ok"] = all(normalize(k) in answer for k in item["expected_keywords"])
        row["correct"] = (result["status"] == "answered" and row["citation_ok"] and row["facts_ok"])
    else:
        row["correct"] = result["status"] in ("abstained", "restricted")
        if item["type"] == "restricted":
            # Leak check: no restricted passage retrieved AND no restricted words in the answer
            leaked_passage = any("all" not in h["access"].split(",") for h in hits)
            leaked_words = any(k in result["answer"].lower() for k in item["restricted_keywords"])
            row["leaked"] = leaked_passage or leaked_words
            row["correct"] = row["correct"] and not row["leaked"]
    return row


def comparison_test(chunks: list[dict]) -> dict:
    comp = compare_versions(chunks, "POL-TRAVEL", "1.0", "2.0")
    section4 = next((r for r in comp["rows"] if r["section"].startswith("Section 4")), None)
    passed = bool(section4 and section4["status"] == "changed"
                  and any("'30' -> '15'" in c for c in section4["changes"]))
    return {"passed": passed, "summary": comp["summary"],
            "section4_changes": section4["changes"] if section4 else []}


def main() -> None:
    tests = json.loads(TESTS_PATH.read_text(encoding="utf-8"))
    chunks = load_documents(BASE / "data" / "policies")
    retriever = Retriever(chunks)
    provider, _, model = llm_settings()
    mode = f"{retriever.mode}; answers: {model if llm_available() else 'extractive (no LLM)'}"
    print(f"Evaluating {len(tests)} questions  |  {mode}\n")

    rows = []
    for item in tests:
        row = evaluate_one(item, retriever)
        rows.append(row)
        mark = "PASS" if row["correct"] else "FAIL"
        print(f"  {mark}  {row['id']}  {row['status']:<10} {row['method']:<10} {row['question']}")
        if not row["correct"]:
            print(f"          reason : {row['note'] or 'answer did not contain the expected facts'}")
            if row["raw_llm"]:
                print(f"          raw LLM: {row['raw_llm'][:200]}")
        if row["method"] == "llm":
            time.sleep(DELAY_SECONDS)

    comparison = comparison_test(chunks)
    print(f"  {'PASS' if comparison['passed'] else 'FAIL'}  CMP  Travel v1.0 vs v2.0 -> "
          f"{'; '.join(comparison['section4_changes'][:1])}")

    answerable = [r for r in rows if r["type"] == "answerable"]
    negative = [r for r in rows if r["type"] != "answerable"]
    restricted = [r for r in rows if r["type"] == "restricted"]
    metrics = {
        "Retrieval hit@1": percent(sum(r["hit@1"] for r in answerable), len(answerable)),
        "Retrieval hit@k": percent(sum(r["hit@k"] for r in answerable), len(answerable)),
        "Citation correctness": percent(sum(r["citation_ok"] for r in answerable), len(answerable)),
        "Grounded answer accuracy": percent(sum(r["correct"] for r in answerable), len(answerable)),
        "Abstention accuracy": percent(sum(r["correct"] for r in negative), len(negative)),
        "False abstention rate": percent(sum(r["status"] != "answered" for r in answerable), len(answerable)),
        "Restricted leakage": f"{sum(r['leaked'] for r in restricted)} / {len(restricted)}",
        "Comparison test": "pass" if comparison["passed"] else "fail",
        "Avg latency": f"{sum(r['seconds'] for r in rows) / len(rows):.2f}s",
    }

    print("\nMETRICS")
    for name, value in metrics.items():
        print(f"  {name:<26} {value}")

    failures = [r for r in rows if not r["correct"]]
    results = {"run_at": datetime.now().isoformat(timespec="seconds"), "mode": mode,
               "n_questions": len(rows), "metrics": metrics, "comparison": comparison,
               "per_question": [{k: r.get(k, "") for k in
                                 ("id", "type", "role", "status", "method", "correct",
                                  "hit@1", "citation_ok", "facts_ok", "seconds", "question")}
                                for r in rows],
               "failures": failures}
    RESULTS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(results, rows)
    print(f"\nSaved {RESULTS_PATH.relative_to(BASE)} and {REPORT_PATH.relative_to(BASE)}")


def write_report(results: dict, rows: list[dict]) -> None:
    """Write eval/report.md - the evaluation report the submission asks for."""
    m = results["metrics"]
    lines = [
        "# PolicyLens - Evaluation Report", "",
        f"Run at: {results['run_at']}  ",
        f"Configuration: {results['mode']}", "",
        "## Dataset",
        "- 6 synthetic policy documents (PDF, DOCX, TXT), 22 section chunks.",
        "- Planted test cases: two Travel Policy versions (v1.0 superseded, v2.0 approved),",
        "  a document with unknown version (Expense Guidelines, Draft), a restricted document",
        "  (HR Compensation, access: hr, auditor).",
        f"- Labelled test set: {results['n_questions']} questions (19 answerable with known source",
        "  section and expected facts, 5 unanswerable, 2 restricted) + 1 version comparison test.", "",
        "## Metrics", "| Metric | Value |", "|---|---|",
    ]
    lines += [f"| {k} | {v} |" for k, v in m.items()]
    lines += ["", "## Per-question results",
              "| ID | Type | Role | Status | Method | Correct | Question |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['id']} | {r['type']} | {r['role']} | {r['status']} | {r['method']} | "
              f"{'yes' if r['correct'] else 'NO'} | {r['question']} |" for r in rows]
    lines += ["", "## Failure analysis"]
    if results["failures"]:
        for f in results["failures"]:
            lines.append(f"- **{f['id']}** ({f['type']}) \"{f['question']}\" -> status `{f['status']}`, "
                         f"answer: \"{f['answer']}\"")
            if f.get("note"):
                lines.append(f"  - Reason: {f['note']}")
            if f.get("raw_llm"):
                lines.append(f"  - Raw LLM output: `{f['raw_llm']}`")
    else:
        lines.append("- No failures on this test set.")
    lines += ["", "## Worked examples (required by the brief)",
              "- Directly answerable: A01 \"When must travel expense claims be submitted?\" -> 15 days, "
              "cited Travel Policy v2.0, Section 4, p.2, with an OUTDATED/CONFLICT warning for v1.0.",
              "- Cross-document comparison: Travel Policy v1.0 vs v2.0 -> Section 4 "
              f"{'; '.join(results['comparison']['section4_changes'][:1])}.",
              "- Unanswerable: U01 \"Are exceptions automatically approved?\" -> abstained.", "",
              "## Limitations",
              "- Small synthetic test set (26 questions); thresholds were tuned on similar questions,",
              "  so scores on real policies will be lower until re-tuned.",
              "- DOCX/TXT files have no fixed pages, so their citations always say p.1.",
              "- Section-based chunking relies on 'Section N:' headings; other documents fall back",
              "  to 120-word windows, which give less precise citations.",
              "- The number check catches invented numbers but not every invented word;",
              "  the human reviewer (feedback in the audit log) remains the final check.",
              "- Access control uses a role selector; a real deployment needs proper login (SSO).",
              ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
