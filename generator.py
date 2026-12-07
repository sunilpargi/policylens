"""
generator.py  -  PART 4 (Owner: P3)
===================================
Job: turn retrieved chunks into a SAFE, CITED answer.

Covers:
  FR-03 Grounded Q&A       -> the LLM may use ONLY the retrieved passages,
                              and must cite them as [S1], [S2] ...
  FR-05 Clause comparison  -> compare two versions section by section
  FR-06 No-answer handling -> abstain when evidence is weak, missing,
                              or when the LLM's answer cannot be verified

Three guardrails against hallucination:
  1. Evidence gate   : if the retriever says evidence is "weak", we never call the LLM.
  2. Strict prompt   : "answer only from the sources, cite every sentence,
                        reply NOT_FOUND if the sources don't answer it".
  3. Answer checker  : after the LLM replies we verify that
                        (a) every citation [S#] points to a real retrieved passage,
                        (b) every number in the answer appears in a cited passage.
                       If a check fails, we abstain instead of showing the answer.

LLM settings come from a .env file (never hard-code API keys):
  LLM_PROVIDER=groq        # groq | gemini | openai | none
  LLM_API_KEY=your_key_here
  LLM_MODEL=               # optional; leave empty for the default
With LLM_PROVIDER=none (or if the LLM fails) we use an "extractive" fallback:
we show the best passage word-for-word, with its citation.
"""

import difflib
import os
import re

from dotenv import load_dotenv

load_dotenv()

PROVIDERS = {
    #           base URL (OpenAI-compatible endpoint)                 default model
    "groq":   ("https://api.groq.com/openai/v1",                        "openai/gpt-oss-120b"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-3.8-flash"),
    "openai": (None,                                                    "gpt-4.1-mini"),
}

NOT_FOUND = "NOT_FOUND"
SUGGEST_MIN_SEMANTIC = 0.30   # weak hits above this are offered as "did you mean" topics

SYSTEM_PROMPT = """You are PolicyLens, a policy assistant for employees and auditors.
Answer the question using ONLY the numbered sources provided. Rules:
1. Every sentence of your answer must end with the source tag(s) it comes from, like [S1] or [S1][S2].
2. Never use outside knowledge. Never invent rules, numbers, dates, deadlines or approvals.
3. If the sources do not clearly answer the question, reply with exactly: NOT_FOUND
4. Prefer sources marked "Approved". If an outdated, draft or unknown-version source says
   something different, give the current rule and briefly mention the difference.
5. You provide information only, never approval or legal/compliance decisions.
6. Keep the answer short: 1 to 3 sentences.
7. Write numbers exactly as they appear in the sources (as digits, e.g. "2 days", not "two days").
8. Cite with separate square-bracket tags exactly like [S1] or [S1][S2] - no other citation style."""

ABSTAIN_MESSAGE = ("The supplied policy documents do not establish this. "
                   "Please rephrase your question, or check with the policy owner.")
RESTRICTED_MESSAGE = ("Relevant information may exist in a document you are not authorized "
                      "to view. Please contact the policy owner or HR.")


# ---------------------------------------------------------------------------
# LLM connection
# ---------------------------------------------------------------------------
def llm_settings() -> tuple[str, str, str]:
    provider = os.getenv("LLM_PROVIDER", "none").strip().lower()
    api_key = os.getenv("LLM_API_KEY", "").strip()
    model = os.getenv("LLM_MODEL", "").strip()
    if provider in PROVIDERS and not model:
        model = PROVIDERS[provider][1]
    return provider, api_key, model


def llm_available() -> bool:
    provider, api_key, _ = llm_settings()
    return provider in PROVIDERS and bool(api_key)


def get_client():
    from openai import OpenAI
    provider, api_key, _ = llm_settings()
    base_url = PROVIDERS[provider][0]
    return OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)


def call_llm(system_prompt: str, user_prompt: str) -> str:
    """Send one request to the LLM. temperature=0 = most predictable answers."""
    _, _, model = llm_settings()
    response = get_client().chat.completions.create(
        model=model,
        temperature=0,
        messages=[{"role": "system", "content": system_prompt},
                  {"role": "user", "content": user_prompt}],
    )
    return (response.choices[0].message.content or "").strip()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def source_label(hit: dict) -> str:
    """Human-readable source line, e.g. 'Travel Policy v2.0 (Approved), Section 4: Claims, p.2'."""
    version = f"v{hit['version']}" if hit["version"] != "unknown" else "version unknown"
    return f"{hit['title']} {version} ({hit['status']}), {hit['section']}, p.{hit['page']}"


def build_context(hits: list[dict]) -> str:
    """Number the passages [S1], [S2]... so the LLM can cite them."""
    blocks = []
    for n, hit in enumerate(hits, start=1):
        flags = f"\nWarnings: {'; '.join(hit['flags'])}" if hit.get("flags") else ""
        blocks.append(f"[S{n}] {source_label(hit)}{flags}\n{hit['text']}")
    return "\n\n".join(blocks)


NUMBER_WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
                "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11",
                "twelve": "12", "fifteen": "15", "eighteen": "18", "twenty": "20",
                "thirty": "30", "ninety": "90"}


def words_to_digits(text: str) -> str:
    """'two days' -> '2 days' so 'two' and '2' are treated as the same number."""
    return re.sub(r"\b(" + "|".join(NUMBER_WORDS) + r")\b",
                  lambda m: NUMBER_WORDS[m.group(1).lower()], text, flags=re.IGNORECASE)


def numbers_in(text: str) -> set[str]:
    """All numbers in a text, e.g. '15', '2.0', '500' (commas removed: 2,500 -> 2500)."""
    return set(re.findall(r"\d+(?:\.\d+)?", words_to_digits(text).replace(",", "")))


def normalize_citations(text: str) -> str:
    """LLMs write citations in different styles. Convert them all to [S1][S2]:
    [S1, S2] -> [S1][S2]     【S1】 or 【S1†L3】 -> [S1]     (S1) -> [S1]     [S1†L3] -> [S1]"""
    text = re.sub(r"【\s*(S\d+)[^】]*】", r"[\1]", text)
    text = re.sub(r"\(\s*(S\d+)\s*\)", r"[\1]", text)
    text = re.sub(r"\[\s*S\d+(?:\s*[,;]\s*S\d+)+\s*\]",
                  lambda m: "".join(f"[{t}]" for t in re.findall(r"S\d+", m.group(0))), text)
    text = re.sub(r"\[\s*(S\d+)[^\]]*\]", r"[\1]", text)
    return text


def make_citation(n: int, hit: dict) -> dict:
    return {"ref": f"S{n}", "label": source_label(hit), "title": hit["title"],
            "version": hit["version"], "status": hit["status"], "section": hit["section"],
            "page": hit["page"], "source_file": hit["source_file"],
            "chunk_id": hit["chunk_id"], "text": hit["text"]}


def verify_answer(answer: str, hits: list[dict], question: str) -> tuple[bool, list[int], str]:
    """Guardrail 3. Returns (ok, cited_source_numbers, reason_if_not_ok)."""
    cited = sorted({int(n) for n in re.findall(r"\[S(\d+)\]", answer)})
    if not cited:
        return False, [], "the answer had no citations"
    invalid = [n for n in cited if n < 1 or n > len(hits)]
    if invalid:
        return False, [], f"the answer cited sources that were not retrieved: {invalid}"
    # Every number in the answer must appear in the cited passages (or the question)
    answer_numbers = numbers_in(re.sub(r"\[S\d+\]", "", answer))
    allowed = numbers_in(question)
    for n in cited:
        allowed |= numbers_in(hits[n - 1]["text"] + " " + source_label(hits[n - 1]))
    unsupported = answer_numbers - allowed
    if unsupported:
        return False, cited, f"the answer contained numbers not found in its sources: {sorted(unsupported)}"
    return True, cited, ""


# ---------------------------------------------------------------------------
# Main function: answer a question (FR-03 + FR-06)
# ---------------------------------------------------------------------------
def answer_question(question: str, retrieval: dict) -> dict:
    """retrieval = the dict returned by Retriever.search().
    Returns {status, answer, citations, warnings, method, note}
      status: "answered" | "abstained" | "restricted"
      method: "llm" | "extractive" | "none"   (how the answer was produced)"""
    hits = retrieval["hits"]
    result = {"question": question, "status": "abstained", "answer": ABSTAIN_MESSAGE,
              "citations": [], "warnings": retrieval.get("warnings", []),
              "method": "none", "note": ""}

    # Guardrail 1: evidence gate
    if retrieval.get("restricted_match"):
        result.update(status="restricted", answer=RESTRICTED_MESSAGE, warnings=[],
                      note="A restricted document matched; its content was not used.")
        return result
    if retrieval["evidence"] != "strong" or not hits:
        result["note"] = "Retrieved passages were too weakly related to the question."
        result["warnings"] = []
        result["suggestions"] = clarifying_suggestions(hits)
        if result["suggestions"]:
            topics = "; ".join(result["suggestions"])
            result["answer"] = (ABSTAIN_MESSAGE + f" Did you mean to ask about one of these topics: {topics}?")
        return result

    # No LLM configured -> extractive fallback (still grounded and cited)
    if not llm_available():
        return extractive_answer(question, hits, result, "No LLM configured (LLM_PROVIDER=none).")

    # Guardrail 2: strict prompt
    user_prompt = f"Sources:\n\n{build_context(hits)}\n\nQuestion: {question}"
    try:
        raw = call_llm(SYSTEM_PROMPT, user_prompt)
    except Exception as error:
        return extractive_answer(question, hits, result, f"LLM call failed ({type(error).__name__}).")

    result["raw_llm"] = raw                      # kept for failure analysis
    raw = normalize_citations(raw)
    if NOT_FOUND in raw:
        result["note"] = "The LLM found no answer in the retrieved passages."
        result["warnings"] = []
        return result

    # Guardrail 3: verify citations and numbers
    ok, cited, reason = verify_answer(raw, hits, question)
    if not ok:
        result["note"] = f"Answer rejected by the citation checker: {reason}."
        result["warnings"] = []
        return result

    result.update(status="answered", answer=raw, method="llm",
                  citations=[make_citation(n, hits[n - 1]) for n in cited])
    # keep only warnings about the documents we actually cited
    cited_titles = {hits[n - 1]["title"] for n in cited}
    result["warnings"] = [w for w in result["warnings"] if any(t in w for t in cited_titles)]
    return result


def clarifying_suggestions(hits: list[dict], min_semantic: float = SUGGEST_MIN_SEMANTIC) -> list[str]:
    """FR-06 'ask clarifying questions': when evidence is too weak to answer, offer the
    closest policy sections as topics the user may have meant (titles only, no content)."""
    topics = []
    for h in hits:
        if h.get("semantic", 0) >= min_semantic:
            topic = f"{h['title']} - {h['section']}"
            if topic not in topics:
                topics.append(topic)
    return topics[:3]


def extractive_answer(question: str, hits: list[dict], result: dict, note: str) -> dict:
    """Fallback without an LLM: quote the best passage exactly, with its citation."""
    best = hits[0]
    result.update(status="answered", method="extractive",
                  answer=f"{best['text']} [S1]",
                  citations=[make_citation(1, best)],
                  note=note + " Showing the best matching passage word-for-word.")
    result["warnings"] = [w for w in result["warnings"] if best["title"] in w]
    return result


# ---------------------------------------------------------------------------
# Clause comparison (FR-05)
# ---------------------------------------------------------------------------
def word_changes(old: str, new: str) -> list[str]:
    """Small list of word-level changes, e.g. "'30' -> '15'"."""
    a, b = old.split(), new.split()
    changes = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b).get_opcodes():
        if tag == "replace":
            changes.append(f"'{' '.join(a[i1:i2])}' -> '{' '.join(b[j1:j2])}'")
        elif tag == "delete":
            changes.append(f"removed '{' '.join(a[i1:i2])}'")
        elif tag == "insert":
            changes.append(f"added '{' '.join(b[j1:j2])}'")
    return changes


def compare_versions(chunks: list[dict], doc_id: str, version_a: str, version_b: str) -> dict:
    """Compare two versions of the same document, section by section.
    The comparison itself is deterministic (difflib), so every difference shown
    is literally supported by the text. The LLM (if available) only writes a
    short summary of these differences."""
    def sections_of(version):
        return {re.search(r"\d+", c["section"]).group() if re.search(r"\d+", c["section"]) else c["section"]: c
                for c in chunks if c["doc_id"] == doc_id and c["version"] == version}

    a, b = sections_of(version_a), sections_of(version_b)
    rows = []
    for key in sorted(set(a) | set(b), key=lambda k: (len(k), k)):
        ca, cb = a.get(key), b.get(key)
        if ca and cb:
            status = "unchanged" if ca["text"] == cb["text"] else "changed"
            changes = [] if status == "unchanged" else word_changes(ca["text"], cb["text"])
        else:
            status, changes = ("added" if cb else "removed"), []
        rows.append({"section": (cb or ca)["section"], "status": status, "changes": changes,
                     "text_a": ca["text"] if ca else "", "text_b": cb["text"] if cb else "",
                     "cite_a": source_label(ca) if ca else "", "cite_b": source_label(cb) if cb else ""})

    summary = ", ".join(f"{r['section'].split(':')[0]} {r['status']}" for r in rows if r["status"] != "unchanged")
    summary = f"Differences: {summary}." if summary else "No differences found."
    method = "deterministic"
    changed = [r for r in rows if r["status"] != "unchanged"]
    if changed and llm_available():
        facts = "\n".join(f"- {r['section']} ({r['status']}): v{version_a}: \"{r['text_a']}\" | "
                          f"v{version_b}: \"{r['text_b']}\"" for r in changed)
        prompt = (f"Summarize these policy differences between v{version_a} and v{version_b} in at most "
                  f"4 short bullet points. Use only the facts below; do not add anything.\n{facts}")
        try:
            llm_summary = call_llm("You summarize policy changes precisely and briefly.", prompt)
            if not (numbers_in(llm_summary) - numbers_in(facts + version_a + version_b)):
                summary, method = llm_summary, "llm summary of deterministic diff"
        except Exception:
            pass
    return {"doc_id": doc_id, "version_a": version_a, "version_b": version_b,
            "rows": rows, "summary": summary, "method": method}


def compare_clauses(chunk_a: dict, chunk_b: dict) -> dict:
    """FR-05 for ANY two excerpts (e.g. Travel Policy Section 4 vs Expense Guidelines
    Section 3). The deterministic part lists the numbers/facts each clause contains;
    the LLM (if available) writes a short comparison that may use ONLY these two texts
    and is rejected if it contains a number not found in them."""
    nums_a, nums_b = numbers_in(chunk_a["text"]), numbers_in(chunk_b["text"])
    result = {
        "label_a": source_label(chunk_a), "label_b": source_label(chunk_b),
        "text_a": chunk_a["text"], "text_b": chunk_b["text"],
        "numbers_only_a": sorted(nums_a - nums_b, key=float),
        "numbers_only_b": sorted(nums_b - nums_a, key=float),
        "numbers_shared": sorted(nums_a & nums_b, key=float),
        "flags": [f for f in (chunk_a.get("flags", []) + chunk_b.get("flags", []))],
        "summary": "", "method": "deterministic",
    }
    if llm_available():
        prompt = (f"[A] {result['label_a']}\n{chunk_a['text']}\n\n"
                  f"[B] {result['label_b']}\n{chunk_b['text']}\n\n"
                  "Compare clause A and clause B in at most 4 short bullet points: what each requires "
                  "and how they differ. Tag each bullet with [A], [B] or [A][B]. Use only these two "
                  "texts; if they cover different situations, say so.")
        try:
            summary = call_llm("You compare policy clauses precisely and briefly.", prompt)
            allowed = numbers_in(chunk_a["text"] + " " + chunk_b["text"] + " "
                                 + result["label_a"] + " " + result["label_b"])
            if not (numbers_in(summary) - allowed):
                result["summary"], result["method"] = summary, "llm summary (number-checked)"
        except Exception:
            pass
    return result


# ---------------------------------------------------------------------------
# Run directly:  python generator.py            -> test questions
#                python generator.py --models   -> list models your key can use
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    provider, api_key, model = llm_settings()
    if "--models" in sys.argv:
        if not llm_available():
            print("Set LLM_PROVIDER and LLM_API_KEY in .env first.")
        else:
            for m in get_client().models.list():
                print(m.id)
        sys.exit()

    from ingest import load_documents
    from retriever import Retriever

    print(f"LLM: provider={provider}  model={model or '-'}  available={llm_available()}\n")
    chunks = load_documents()
    retriever = Retriever(chunks)
    tests = [
        ("When must travel expense claims be submitted?", "employee"),
        ("How often must I change my password?", "employee"),
        ("Are exceptions automatically approved?", "employee"),
        ("What is the salary range for band L2?", "employee"),
    ]
    for question, role in tests:
        out = answer_question(question, retriever.search(question, role))
        print(f"Q: {question}  [role={role}]")
        print(f"   status={out['status']}  method={out['method']}")
        print(f"   A: {out['answer']}")
        for c in out["citations"]:
            print(f"   [{c['ref']}] {c['label']}")
        for w in out["warnings"]:
            print(f"   ! {w}")
        if out["note"]:
            print(f"   note: {out['note']}")
        print()

    comp = compare_versions(chunks, "POL-TRAVEL", "1.0", "2.0")
    print(f"COMPARE Travel Policy v1.0 vs v2.0  ({comp['method']})")
    for r in comp["rows"]:
        print(f"   {r['section']:<28} {r['status']:<10} {'; '.join(r['changes'][:3])}")
    print(f"   Summary: {comp['summary']}")
