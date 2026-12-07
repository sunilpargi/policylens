# PolicyLens — 20-minute Demo Script

**Before the panel arrives (5 min):**
- `python -m streamlit run app.py` is running, browser on http://localhost:8501, role = **employee**
- Audit log cleared for a clean demo: delete `logs\audit.jsonl` (optional)
- `python evaluate.py` already run → Metrics tab filled
- VS Code open with the 6 files; `eval\report.md` and `README.md` open
- `.env` NOT visible on screen (it contains the API key)
- Backup: if Wi-Fi fails, set `LLM_PROVIDER=none` in `.env` and restart → extractive mode still works

---

## 0:00 – 2:00 · P1 — Problem and approach
> "Employees and auditors waste time searching long policies, pick up outdated versions, and generic AI
> chatbots invent rules — a compliance risk. PolicyLens answers only from approved documents, cites the exact
> clause, warns about outdated versions, protects restricted documents, and says 'I don't know' when the
> evidence is missing."
- Show the README architecture diagram (one sentence per box).

## 2:00 – 5:00 · P1 — Ingestion (FR-01)
- **Documents tab**: 6 files in 3 formats; point at **version unknown** (Expense Guidelines),
  **Superseded** (Travel v1.0), **access hr,auditor** (HR Compensation).
> "We chunk by section because each section is one complete rule — that gives clean citations."
- Optional: upload a new TXT file from the sidebar → it appears in the Documents tab.

## 5:00 – 9:00 · P2 — Retrieval, versions, access (FR-02, FR-04, FR-07)
1. **Ask (employee):** "When must travel expense claims be submitted?"
   - Answer: 15 days, citation **[S1] Travel Policy v2.0, Section 4, p.2** → click to open the passage.
   - Point at the **OUTDATED** and **CONFLICT** warnings.
   - Open **Retrieved passages and scores** → explain semantic vs keyword score.
   > "Hybrid search: 70% meaning, 30% exact keywords. Old versions rank lower and are flagged."
2. **Ask (employee):** "What is the salary range for band L2?" → 🔒 restricted.
3. Switch role to **hr**, ask again → answer with citation.
   > "Restricted chunks are removed before ranking, so they never reach the LLM for an unauthorized user."

## 9:00 – 13:00 · P3 — Grounding and guardrails (FR-03, FR-05, FR-06)
1. **Ask:** "Are exceptions automatically approved?" → abstains.
   Then **Ask:** "How do I get reimbursed for hotel stays?" → abstains **and asks a clarifying question**
   ("Did you mean… Travel Policy – Section 4: Claims?"); click the suggestion, then **Ask** → cited answer.
   > "It didn't guess about hotels — it pointed the user to the closest real section and let them confirm."
   > "Three layers: evidence gate, strict prompt, and a code checker that verifies every citation and number."
2. **Compare tab:** Travel Policy 1.0 vs 2.0 → Section 4 `'30' -> '15'`, Section 5 added.
   Switch to **Any two clauses** → Travel Policy v2.0 Section 4 vs Expense Guidelines Section 3 →
   15 days (travel) vs 30 days (non-travel), with Draft / unknown-version warnings.
   > "The diff is deterministic, so every difference shown is literally in the text; the LLM only summarizes."
3. Show `verify_answer()` in `generator.py` for 30 seconds.

## 13:00 – 17:00 · P4 — Audit and evaluation (FR-08, FR-09)
1. Click 👍 on an answer, switch role to **auditor** → **Audit Log** tab: every question, role, status,
   citations, feedback; the HR answer is **[REDACTED]**. Download the CSV.
   > "Append-only and reproducible: chunk IDs, versions, scores and model are stored for every answer."
2. **Metrics tab** → 26 labelled questions, all metrics.
3. Tell the before/after story:
   > "First run: 79% grounded accuracy although retrieval was 100%. The failure analysis showed our checker
   > rejected valid citation formats like [S1, S2]. We normalized formats without loosening safety rules →
   > 100%. The thresholds were tuned on a small synthetic set, so real-world scores would be lower."

## 17:00 – 20:00 · All — Limitations, challenges, questions
- Limitations: small synthetic test set, role selector instead of SSO, DOCX citations show p.1.
- Challenges: Windows Application Control blocked pip.exe and a pandas DLL; Python 3.14 couldn't install
  ChromaDB → we adapted (python -m, FastEmbed + NumPy + BM25, pandas-free UI).
- Questions: each person answers about **their own file**.

---

## Likely panel questions (and who answers)
| Question | Who | Short answer |
|---|---|---|
| Why not just send the whole document to the LLM? | P2 | Cost, latency, and precise citations; retrieval also lets us enforce access control before the LLM. |
| What is an embedding? | P2 | A 384-number vector representing meaning; similar meanings → high cosine similarity. |
| Why hybrid search? | P2 | Embeddings miss exact terms (USB, L2); BM25 misses synonyms. Together they rank better. |
| How do you stop hallucinations? | P3 | Evidence gate, strict prompt with NOT_FOUND, and code verification of citations and numbers. |
| What if the LLM is down? | P3 | Extractive fallback: shows the best passage verbatim with citation. |
| How did you choose thresholds? | P2 | Measured scores on 25 answerable/unanswerable questions; similarity alone overlapped, so we combined it with keyword overlap. |
| How is restricted content protected? | P2/P4 | Filtered before ranking; redacted in logs; audit tab auditor-only. |
| Is 100% realistic? | P4 | No — small synthetic set tuned on similar questions; the report states this limitation. |
| How would you scale it? | P1 | Persistent vector DB, document versioning service, SSO roles, scheduled re-evaluation. |
