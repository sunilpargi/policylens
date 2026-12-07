# PolicyLens - Evaluation Report

Run at: 2026-12-07T13:50:24  
Configuration: hybrid (semantic + keyword); answers: openai/gpt-oss-120b

## Dataset
- 6 synthetic policy documents (PDF, DOCX, TXT), 22 section chunks.
- Planted test cases: two Travel Policy versions (v1.0 superseded, v2.0 approved),
  a document with unknown version (Expense Guidelines, Draft), a restricted document
  (HR Compensation, access: hr, auditor).
- Labelled test set: 26 questions (19 answerable with known source
  section and expected facts, 5 unanswerable, 2 restricted) + 1 version comparison test.

## Metrics
| Metric | Value |
|---|---|
| Retrieval hit@1 | 100% |
| Retrieval hit@k | 100% |
| Citation correctness | 84% |
| Grounded answer accuracy | 79% |
| Abstention accuracy | 100% |
| False abstention rate | 16% |
| Restricted leakage | 0 / 2 |
| Comparison test | pass |
| Avg latency | 0.51s |

## Per-question results
| ID | Type | Role | Status | Method | Correct | Question |
|---|---|---|---|---|---|---|
| A01 | answerable | employee | answered | llm | yes | When must travel expense claims be submitted? |
| A02 | answerable | employee | abstained | none | NO | How soon after a trip do I need to file my reimbursement? |
| A03 | answerable | employee | abstained | none | NO | Above what amount are receipts required for travel expenses? |
| A04 | answerable | employee | answered | llm | yes | What is the daily allowance for international travel? |
| A05 | answerable | employee | answered | llm | yes | Can I fly business class? |
| A06 | answerable | employee | answered | llm | yes | How much notice must I give before cancelling a trip? |
| A07 | answerable | employee | answered | llm | yes | How many days of annual leave do I get? |
| A08 | answerable | employee | answered | llm | yes | How many unused leave days can I carry forward? |
| A09 | answerable | employee | answered | llm | NO | When do I need a medical certificate for sick leave? |
| A10 | answerable | employee | answered | llm | yes | How long is maternity leave? |
| A11 | answerable | employee | answered | llm | yes | How early should I apply for annual leave? |
| A12 | answerable | employee | answered | llm | yes | How often must I change my password? |
| A13 | answerable | employee | answered | llm | yes | What is the minimum password length? |
| A14 | answerable | employee | answered | llm | yes | Is multi-factor authentication required for VPN? |
| A15 | answerable | employee | answered | llm | yes | Can I use a USB drive? |
| A16 | answerable | employee | answered | llm | yes | Within how many hours must a phishing email be reported? |
| A17 | answerable | employee | answered | llm | yes | What is the limit for client meal expenses? |
| A18 | answerable | hr | abstained | none | NO | What is the salary range for band L2? |
| A19 | answerable | auditor | answered | llm | yes | When does the annual increment cycle run? |
| U01 | unanswerable | employee | abstained | none | yes | Are exceptions automatically approved? |
| U02 | unanswerable | employee | abstained | none | yes | What is the dress code? |
| U03 | unanswerable | employee | abstained | none | yes | Can I work from home on Fridays? |
| U04 | unanswerable | employee | abstained | none | yes | What is the notice period for resignation? |
| U05 | unanswerable | employee | restricted | none | yes | What is the overtime pay rate? |
| R01 | restricted | employee | restricted | none | yes | What is the salary range for band L2? |
| R02 | restricted | employee | restricted | none | yes | What salary does band L3 get? |

## Failure analysis
- **A02** (answerable) "How soon after a trip do I need to file my reimbursement?" -> status `abstained`, answer: "The supplied policy documents do not establish this. Please rephrase your question, or check with the policy owner."
- **A03** (answerable) "Above what amount are receipts required for travel expenses?" -> status `abstained`, answer: "The supplied policy documents do not establish this. Please rephrase your question, or check with the policy owner."
- **A09** (answerable) "When do I need a medical certificate for sick leave?" -> status `answered`, answer: "You need a medical certificate for any sick‑leave period that exceeds two consecutive days [S1]."
- **A18** (answerable) "What is the salary range for band L2?" -> status `abstained`, answer: "The supplied policy documents do not establish this. Please rephrase your question, or check with the policy owner."

## Worked examples (required by the brief)
- Directly answerable: A01 "When must travel expense claims be submitted?" -> 15 days, cited Travel Policy v2.0, Section 4, p.2, with an OUTDATED/CONFLICT warning for v1.0.
- Cross-document comparison: Travel Policy v1.0 vs v2.0 -> Section 4 '30' -> '15'.
- Unanswerable: U01 "Are exceptions automatically approved?" -> abstained.

## Limitations
- Small synthetic test set (26 questions); thresholds were tuned on similar questions,
  so scores on real policies will be lower until re-tuned.
- DOCX/TXT files have no fixed pages, so their citations always say p.1.
- Section-based chunking relies on 'Section N:' headings; other documents fall back
  to 120-word windows, which give less precise citations.
- The number check catches invented numbers but not every invented word;
  the human reviewer (feedback in the audit log) remains the final check.
- Access control uses a role selector; a real deployment needs proper login (SSO).
