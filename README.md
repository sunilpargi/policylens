# PolicyLens — Grounded Policy Q&A & Compliance Evidence Assistant

HCLTech Future Ready AI Engineer Hackathon · **Use Case 2: AI-Powered Policy Document Q&A and Compliance Evidence Assistant**

PolicyLens answers questions about company policies **only from the uploaded documents**, cites the exact
document, version, section and page for every answer, warns about outdated or conflicting versions, hides
restricted documents from unauthorized roles, and **abstains** when the documents do not support an answer.
It provides traceable information — not legal or compliance approval.

---

## 1. Requirements coverage

| ID | Requirement | Where | How |
|---|---|---|---|
| FR-01 | Document ingestion | `ingest.py` | Reads PDF (pypdf), DOCX (python-docx), TXT; parses a metadata header (title, ID, version, effective date, status, access) |
| FR-02 | Indexing / retrieval | `retriever.py` | Section-level chunks; hybrid search = 0.7 × semantic (all-MiniLM-L6-v2) + 0.3 × BM25 keywords |
| FR-03 | Grounded Q&A | `generator.py` | LLM sees only numbered sources `[S1]…`; must cite every sentence; output verified in code |
| FR-04 | Version awareness | `retriever.py` | Non-approved docs ranked lower (×0.85); OUTDATED / NOT APPROVED / UNKNOWN VERSION flags; CONFLICT detection when the same section differs across versions |
| FR-05 | Clause comparison | `generator.py` → `compare_versions()`, `compare_clauses()` | (a) two versions of one policy: deterministic section-by-section diff (`difflib`); (b) **any two clauses across documents**: side-by-side texts + numbers unique to each; the LLM only summarizes, and every summary is number-checked |
| FR-06 | No-answer handling | `retriever.py` + `generator.py` | Evidence gate before the LLM, `NOT_FOUND` instruction, citation/number checker after it; when evidence is weak, the closest topics are offered as **clarifying "Did you mean…?" follow-ups** (titles only, no content) |
| FR-07 | Access controls | `retriever.py`, `audit.py`, `app.py` | Restricted chunks removed **before** ranking; restricted text redacted in logs; audit log visible to auditors only |
| FR-08 | Feedback / audit | `audit.py` | Append-only JSON Lines log: question, role, retrieved chunk IDs + scores, answer, citations, model, feedback |
| FR-09 | Evaluation metrics | `evaluate.py` | 26 labelled questions + comparison test → `eval/results.json` and `eval/report.md` |

---

## 2. Architecture

```
 INGESTION (once)                                   QUERY (every question)
 ───────────────                                    ──────────────────────
 data/policies/*.pdf|docx|txt                        Question + role (employee / hr / auditor)
        │                                                   │
        ▼                                                   ▼
 ingest.py  read → parse header → chunk by section   retriever.py
        │   (chunk = text + title, version, date,        1. remove chunks the role cannot access (FR-07)
        │    status, access, file, page, section)        2. score: 0.7 semantic + 0.3 BM25 (FR-02)
        ▼                                                 3. penalize superseded/draft; flag + detect conflicts (FR-04)
 retriever.py  build index                               4. evidence check: strong / weak (FR-06)
   • MiniLM embeddings (384-d vectors, NumPy)               │
   • BM25 keyword index                                     ▼
                                                     generator.py
                                                         weak/restricted → abstain (no LLM call)
                                                         strong → LLM with numbered sources [S1]..[Sn]
                                                         → normalize citations → verify citations + numbers
                                                         → answer with citations, or abstain (FR-03, FR-06)
                                                            │
                                                            ▼
                                                     audit.py  append-only log (FR-08)
                                                            │
                                                            ▼
                                                     app.py  Streamlit UI: Ask · Compare · Documents · Audit Log · Metrics
```

### Project structure
```
policylens/
├── app.py                   Streamlit web app (Part 6)
├── ingest.py                Read + chunk documents (Part 2)
├── retriever.py             Hybrid search, access + version control (Part 3)
├── generator.py             Grounded answers, guardrails, comparison (Part 4)
├── audit.py                 Append-only audit log (Part 5)
├── evaluate.py              Evaluation + report (Part 7)
├── requirements.txt
├── .env                     LLM settings (NOT committed)
├── data/policies/           6 synthetic policies (PDF, DOCX, TXT)
├── eval/test_questions.json Labelled test set
├── eval/report.md           Generated evaluation report
├── scripts/make_sample_docs.py  Creates the synthetic policies (Part 1)
├── index/models/            Downloaded embedding model (NOT committed)
└── logs/audit.jsonl         Audit log (NOT committed)
```

---

## 3. Setup (Windows, Python 3.10–3.14)

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python scripts\make_sample_docs.py
```

Create `.env` (never commit it):
```
LLM_PROVIDER=groq            # groq | gemini | openai | none
LLM_API_KEY=your_key_here
LLM_MODEL=openai/gpt-oss-120b
```
`python generator.py --models` lists the models your key can use. With `LLM_PROVIDER=none` the system runs in
**extractive mode** (quotes the best passage verbatim with its citation) — no key needed.

Run:
```bat
python -m streamlit run app.py      # web app at http://localhost:8501
python evaluate.py                  # evaluation -> eval/results.json, eval/report.md
python evaluate.py --no-llm         # evaluation without the LLM
```
Each module can also be tested alone: `python ingest.py`, `python retriever.py`, `python generator.py`, `python audit.py`.

> Note: on laptops with Windows Application Control, always start tools with `python -m ...`
> (e.g. `python -m pip`, `python -m streamlit`) — direct `.exe` launchers may be blocked.

---

## 4. Design decisions

### Ingestion and chunking strategy
- **One chunk per policy section** (`Section N: …`). A section is one complete rule, so a chunk never cuts a
  rule in half, and every chunk maps to a clean citation (document, version, section, page).
- PDF text is extracted page by page → real page numbers. DOCX/TXT have no fixed pages → cited as p.1.
- Lines wrapped mid-sentence by PDF extraction are re-joined.
- **Fallback**: documents without section headings are split into 120-word windows with 30-word overlap.
- Missing metadata becomes `unknown` and is flagged later (e.g. Expense Guidelines has no version).

### Retrieval design
- **Hybrid score = 0.7 × cosine similarity (all-MiniLM-L6-v2, via FastEmbed) + 0.3 × BM25** (normalized 0–1).
  Semantic search handles synonyms ("file my reimbursement" ≈ "submit claims"); BM25 rewards exact terms
  ("USB", "VPN", "INR 500").
- **Evidence check** (measured on 25 questions): strong if semantic ≥ 0.50, or semantic ≥ 0.25 and ≥ 50% of
  the question's key words appear in the passage. Similarity alone could not separate answerable from
  unanswerable questions (e.g. "USB drive" 0.29 vs. "notice period" 0.44).
- Hits below 60% of the best score are dropped; top-k = 4.
- If the embedding model cannot be downloaded, the system automatically falls back to keyword-only search.

### Version handling
- Each document has a `Document ID`; versions share the ID (Travel Policy v1.0 and v2.0 = `POL-TRAVEL`).
- Approved documents rank first; superseded / draft / unknown-version documents get a 0.85 penalty and a warning.
- If the same section of the same document is retrieved in two versions, a **CONFLICT** warning names the
  current version. The LLM is instructed to give the current rule and mention the difference.

### Hallucination controls (three layers)
1. **Evidence gate** — weak evidence or a restricted match → abstain without calling the LLM.
2. **Strict prompt** — only numbered sources, cite every sentence, `NOT_FOUND` if unsupported, no approvals,
   digits exactly as in the sources, temperature 0.
3. **Answer checker (code)** — citation styles are normalized (`[S1, S2]`, `【S1】` → `[S1][S2]`); every
   citation must point to a retrieved passage; every number in the answer must appear in a cited passage.
   Any failure → abstain. If the LLM is unreachable → extractive fallback.

### Security and access assumptions
- Roles: `employee`, `hr`, `auditor`. A document's `Access:` header lists allowed roles (`all` = everyone).
- Restricted chunks are filtered **before** ranking, so they can never reach the LLM prompt for an
  unauthorized role. The user is only told that a restricted document may contain relevant information.
- The audit log stores restricted passages and answers as `[REDACTED]` (chunk IDs are kept for traceability),
  and the Audit Log tab is visible only to auditors.
- API keys live in `.env`, which is git-ignored.
- **Assumption:** the role is chosen in the sidebar for the demo; production would use real authentication (SSO).

---

## 5. Evaluation results

Test set: 26 labelled questions (19 answerable, 5 unanswerable, 2 restricted) + 1 version-comparison test.
Full details: `eval/report.md`.

| Metric | First run | After fix |
|---|---|---|
| Retrieval hit@1 | 100% | 100% |
| Retrieval hit@k | 100% | 100% |
| Citation correctness | 84% | **100%** |
| Grounded answer accuracy | 79% | **100%** |
| Abstention accuracy | 100% | 100% |
| False abstention rate | 16% | **0%** |
| Restricted leakage | 0 / 2 | 0 / 2 |
| Comparison test | pass | pass |

**Failure analysis of the first run:** retrieval was perfect, so all four failures were in the answer step.
The LLM (`gpt-oss-120b`) used citation formats our checker did not recognize (e.g. `[S1, S2]`), so correct
answers were rejected as "uncited" (A02, A03, A18), and it wrote "two" instead of "2" (A09).
**Fix:** normalize citation formats and number words before checking — without relaxing any safety rule.

### Worked examples (required by the brief)
| Type | Question | Result |
|---|---|---|
| Directly answerable | "When must travel expense claims be submitted?" | "Within 15 days of trip completion" — Travel Policy v2.0, Section 4, p.2, with OUTDATED + CONFLICT warnings for v1.0 |
| Version comparison | Compare Travel Policy v1.0 vs v2.0 | Section 4 changed: `'30' -> '15'`; receipts now only above INR 500; Section 5 (Cancellations) added |
| Cross-document comparison | Travel Policy v2.0 §4 vs Expense Guidelines §3 | Travel claims 15 days vs non-travel claims 30 days; flags that Expense Guidelines is Draft with unknown version |
| Unanswerable | "Are exceptions automatically approved?" | Abstained: "The supplied policy documents do not establish this…" |

---

## 6. Limitations
- Small synthetic test set; thresholds were tuned on similar questions, so real-world scores will be lower
  until re-tuned on real documents.
- Section chunking depends on `Section N:` headings; the fallback windows give less precise citations.
- DOCX/TXT citations always show p.1.
- The number check catches invented numbers but not every invented word; human review (feedback in the audit
  log) remains the final check.
- A restricted-match notice can appear for a topic the restricted document does not actually cover
  (e.g. "overtime pay rate" matched the HR Compensation Policy more strongly than any public document).
- Role selection is a demo control, not authentication. The in-memory index is rebuilt at start-up, which is
  fine for tens of documents but would need a persistent vector database at scale.

## 7. Challenges we solved
- Windows Application Control blocked `pip.exe` and a pandas DLL → used `python -m …` for all tools and removed
  pandas from the app.
- Python 3.14 could not install ChromaDB → replaced it with FastEmbed + NumPy + BM25 (same MiniLM model).
- First LLM evaluation exposed a too-strict citation checker → fixed with normalization, verified by re-evaluation.

## 8. Team
| Member | Ownership |
|---|---|
| P1 | Data & ingestion (`make_sample_docs.py`, `ingest.py`), Git |
| P2 | Retrieval, access & version control (`retriever.py`) |
| P3 | Grounded generation & guardrails (`generator.py`) |
| P4 | Audit, UI, evaluation (`audit.py`, `app.py`, `evaluate.py`), demo |
