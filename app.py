"""
app.py  -  PART 6 (Owner: P4)
=============================
The PolicyLens web app (Streamlit). Run with:
    python -m streamlit run app.py

Layout:
  Sidebar : choose your ROLE (employee / hr / auditor), upload new policies,
            see system status
  Tabs    : Ask  |  Compare  |  Documents  |  Audit Log  |  Metrics

Streamlit re-runs this whole script on every click, so:
  * @st.cache_resource keeps the Retriever (and the embedding model) in memory
  * st.session_state remembers the last answer between clicks
"""

import csv
import io
import json
import os
from collections import Counter
from pathlib import Path

import streamlit as st

import audit
from generator import (answer_question, compare_clauses, compare_versions, llm_available,
                       llm_settings, source_label)
from ingest import SUPPORTED_EXTENSIONS, load_documents
from retriever import ROLES, Retriever, can_access

POLICY_DIR = Path(__file__).resolve().parent / "data" / "policies"
RESULTS_PATH = Path(__file__).resolve().parent / "eval" / "results.json"
EXAMPLES = [
    "When must travel expense claims be submitted?",
    "How often must I change my password?",
    "What is the salary range for band L2?",
    "Are exceptions automatically approved?",
]

st.set_page_config(page_title="PolicyLens", page_icon="📘", layout="wide")

# On Streamlit Cloud the API key comes from "Secrets" (not a .env file).
# Copy them into environment variables so generator.py finds them the same way.
try:
    for key, value in st.secrets.items():
        os.environ.setdefault(key, str(value))
except Exception:
    pass   # running locally without secrets.toml -> .env is used instead


@st.cache_resource(show_spinner="Indexing policy documents...")
def get_retriever() -> Retriever:
    return Retriever(load_documents(POLICY_DIR))


def use_example(text: str) -> None:
    """Button callback: put an example question into the text box."""
    st.session_state["question"] = text


def show_table(rows: list[dict]) -> None:
    """Show a list of dicts as a Markdown table.
    (We avoid st.dataframe/pandas: the laptop's security policy blocks a pandas DLL.)"""
    if not rows:
        st.write("(no rows)")
        return
    headers = list(rows[0].keys())

    def cell(value) -> str:
        return str(value).replace("|", "/").replace("\n", " ")

    lines = ["| " + " | ".join(headers) + " |",
             "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(cell(r.get(h, "")) for h in headers) + " |" for r in rows]
    st.markdown("\n".join(lines))


def to_csv(rows: list[dict]) -> str:
    """Turn a list of dicts into CSV text (for the download button)."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


retriever = get_retriever()
provider, _, model = llm_settings()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("📘 PolicyLens")
    st.caption("Grounded policy Q&A with exact citations")
    role = st.selectbox("Your role", ROLES,
                        help="Employees cannot see restricted documents (e.g. HR Compensation).")

    st.divider()
    st.subheader("Upload policies")
    uploads = st.file_uploader("PDF, DOCX or TXT", type=[e.strip(".") for e in SUPPORTED_EXTENSIONS],
                               accept_multiple_files=True)
    if uploads and st.button("Add to index", type="primary"):
        for f in uploads:
            (POLICY_DIR / Path(f.name).name).write_bytes(f.getbuffer())
        get_retriever.clear()          # rebuild the index with the new files
        st.success(f"Added {len(uploads)} file(s). Re-indexing...")
        st.rerun()

    st.divider()
    st.subheader("System status")
    st.write(f"**Search:** {retriever.mode}")
    st.write(f"**LLM:** {model if llm_available() else 'none (extractive mode)'}")
    st.write(f"**Indexed:** {len({c['source_file'] for c in retriever.chunks})} documents, "
             f"{len(retriever.chunks)} chunks")

tab_ask, tab_compare, tab_docs, tab_audit, tab_metrics = st.tabs(
    ["💬 Ask", "🔀 Compare", "📄 Documents", "🧾 Audit Log", "📊 Metrics"])

# ---------------------------------------------------------------------------
# Tab 1: Ask (FR-03, FR-04, FR-06, FR-07, FR-08)
# ---------------------------------------------------------------------------
with tab_ask:
    st.subheader("Ask a policy question")
    st.caption("Try an example:")
    cols = st.columns(len(EXAMPLES))
    for col, example in zip(cols, EXAMPLES):
        col.button(example, on_click=use_example, args=(example,), key=f"ex_{example}")

    with st.form("ask_form"):
        question = st.text_input("Your question", key="question",
                                 placeholder="e.g. How many days of annual leave do I get?")
        submitted = st.form_submit_button("Ask", type="primary")

    if submitted and question.strip():
        with st.spinner("Searching policies..."):
            retrieval = retriever.search(question, role)
            result = answer_question(question, retrieval)
            query_id = audit.log_query(role, question, retrieval, result,
                                       model if llm_available() else "")
        st.session_state["last"] = {"retrieval": retrieval, "result": result,
                                    "id": query_id, "role": role}

    last = st.session_state.get("last")
    if last:
        result, retrieval = last["result"], last["retrieval"]
        st.markdown(f"**Q:** {result['question']}  ·  role: `{last['role']}`")

        if result["status"] == "answered":
            st.success(result["answer"])
        elif result["status"] == "restricted":
            st.error("🔒 " + result["answer"])
        else:
            st.warning("🤷 " + result["answer"])
        if result["note"]:
            st.caption(f"ℹ️ {result['note']}  ·  method: {result['method']}")

        # FR-06 clarifying question: offer the closest topics as one-click follow-ups
        if result.get("suggestions"):
            st.markdown("**Did you mean one of these topics?**")
            for topic in result["suggestions"]:
                follow_up = f"What does the {topic.replace(' - ', ' ')} say?"
                st.button(topic, key=f"sugg_{last['id']}_{topic}",
                          on_click=use_example, args=(follow_up,))

        for w in result["warnings"]:
            st.warning(f"⚠️ {w}")

        if result["citations"]:
            st.markdown("**Citations**")
            for c in result["citations"]:
                with st.expander(f"[{c['ref']}] {c['label']}  ·  {c['source_file']}"):
                    st.write(c["text"])

        with st.expander("🔎 Retrieved passages and scores (evidence)"):
            if retrieval["hits"] and result["status"] != "restricted":
                show_table([{
                    "source": f"{h['title']} v{h['version']} · {h['section']} · p.{h['page']}",
                    "score": h["score"], "semantic": h["semantic"],
                    "keyword": h["keyword"], "flags": "; ".join(h["flags"])}
                    for h in retrieval["hits"]])
            st.caption(f"Evidence: {retrieval['evidence']}  ·  search: {retrieval['mode']}")

        st.markdown("**Was this answer helpful?**")
        c1, c2, c3 = st.columns([1, 1, 4])
        comment = c3.text_input("Comment (optional)", key=f"comment_{last['id']}",
                                label_visibility="collapsed", placeholder="Optional comment")
        if c1.button("👍 Yes", key=f"up_{last['id']}"):
            audit.log_feedback(last["id"], "up", comment, role)
            st.toast("Feedback saved")
        if c2.button("👎 No", key=f"down_{last['id']}"):
            audit.log_feedback(last["id"], "down", comment, role)
            st.toast("Feedback saved")

# ---------------------------------------------------------------------------
# Tab 2: Compare versions (FR-05)
# ---------------------------------------------------------------------------
with tab_compare:
    visible = [c for c in retriever.chunks if can_access(c, role)]
    mode = st.radio("Compare", ["Two versions of one policy", "Any two clauses (cross-document)"],
                    horizontal=True)

    # --- Mode 1: two versions of the same policy (section-by-section diff) ---
    if mode == "Two versions of one policy":
        st.subheader("Compare two versions of a policy")
        docs = {}
        for c in visible:
            docs.setdefault(c["doc_id"], {"title": c["title"], "versions": set()})["versions"].add(c["version"])
        multi = {d: v for d, v in docs.items() if len(v["versions"]) >= 2}

        if not multi:
            st.info("No document with two or more versions is visible for your role.")
        else:
            doc_id = st.selectbox("Document", list(multi), format_func=lambda d: multi[d]["title"])
            versions = sorted(multi[doc_id]["versions"])
            ca, cb = st.columns(2)
            va = ca.selectbox("Older version", versions, index=0)
            vb = cb.selectbox("Newer version", versions, index=len(versions) - 1)
            if st.button("Compare", type="primary"):
                comp = compare_versions(visible, doc_id, va, vb)
                st.info(comp["summary"])
                st.caption(f"Method: {comp['method']}")
                for r in comp["rows"]:
                    icon = {"unchanged": "⚪", "changed": "🟠", "added": "🟢", "removed": "🔴"}[r["status"]]
                    with st.expander(f"{icon} {r['section']} - {r['status']}",
                                     expanded=r["status"] != "unchanged"):
                        if r["changes"]:
                            st.markdown("**Changes:** " + "; ".join(r["changes"]))
                        left, right = st.columns(2)
                        left.markdown(f"**v{va}**  \n{r['text_a'] or '_(not present)_'}")
                        left.caption(r["cite_a"])
                        right.markdown(f"**v{vb}**  \n{r['text_b'] or '_(not present)_'}")
                        right.caption(r["cite_b"])

    # --- Mode 2: any two clauses, even from different documents ---
    else:
        st.subheader("Compare any two policy clauses")
        options = {c["chunk_id"]: c for c in visible}
        labels = {cid: source_label(c) for cid, c in options.items()}
        ids = list(options)
        ca, cb = st.columns(2)
        id_a = ca.selectbox("Clause A", ids, format_func=lambda i: labels[i], key="clause_a")
        id_b = cb.selectbox("Clause B", ids, index=min(1, len(ids) - 1),
                            format_func=lambda i: labels[i], key="clause_b")
        if st.button("Compare clauses", type="primary"):
            chunk_a = dict(options[id_a], flags=retriever.version_flags(options[id_a]))
            chunk_b = dict(options[id_b], flags=retriever.version_flags(options[id_b]))
            comp = compare_clauses(chunk_a, chunk_b)
            if comp["summary"]:
                st.info(comp["summary"])
            st.caption(f"Method: {comp['method']}")
            for flag in dict.fromkeys(comp["flags"]):
                st.warning(f"⚠️ {flag}")
            left, right = st.columns(2)
            left.markdown(f"**[A] {comp['label_a']}**  \n{comp['text_a']}")
            right.markdown(f"**[B] {comp['label_b']}**  \n{comp['text_b']}")
            show_table([{"numbers only in A": ", ".join(comp["numbers_only_a"]) or "-",
                         "numbers only in B": ", ".join(comp["numbers_only_b"]) or "-",
                         "numbers in both": ", ".join(comp["numbers_shared"]) or "-"}])

# ---------------------------------------------------------------------------
# Tab 3: Documents (what is indexed, with version + access info)
# ---------------------------------------------------------------------------
with tab_docs:
    st.subheader("Indexed documents")
    rows = {}
    for c in retriever.chunks:
        r = rows.setdefault(c["source_file"], {
            "file": c["source_file"], "title": c["title"], "doc_id": c["doc_id"],
            "version": c["version"], "effective_date": c["effective_date"],
            "status": c["status"], "access": c["access"], "chunks": 0,
            "visible to you": "yes" if can_access(c, role) else "no"})
        r["chunks"] += 1
    show_table(list(rows.values()))
    st.caption("Version 'unknown' and status other than 'Approved' are flagged in answers.")

# ---------------------------------------------------------------------------
# Tab 4: Audit Log (FR-08) - auditors only
# ---------------------------------------------------------------------------
with tab_audit:
    st.subheader("Audit log")
    if role != "auditor":
        st.info("🔒 Only the **auditor** role can view the audit log. Switch role in the sidebar.")
    else:
        log = audit.read_log()
        if not log:
            st.write("No questions logged yet.")
        else:
            table = [{
                "time": r["time"], "id": r["id"], "role": r["role"], "question": r["question"],
                "status": r["status"], "method": r["method"], "answer": r["answer"],
                "citations": " / ".join(r["citations"]), "feedback": r["feedback"],
                "comment": r["feedback_comment"]} for r in reversed(log)]
            show_table(table)
            st.download_button("Download CSV", to_csv(table), "audit_log.csv", "text/csv")
            chosen = st.selectbox("Inspect a record", [row["id"] for row in table])
            record = next(r for r in log if r["id"] == chosen)
            st.json(record)

# ---------------------------------------------------------------------------
# Tab 5: Metrics (FR-09)
# ---------------------------------------------------------------------------
with tab_metrics:
    st.subheader("Evaluation metrics")
    if RESULTS_PATH.exists():
        results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        metrics = results["metrics"]
        cols = st.columns(len(metrics))
        for col, (name, value) in zip(cols, metrics.items()):
            col.metric(name, value)
        st.caption(f"Test set: {results['n_questions']} questions · run at {results['run_at']} "
                   f"· mode: {results['mode']}")
        show_table(results["per_question"])
    else:
        st.info("No evaluation results yet. Run:  `python evaluate.py`")

    st.subheader("Live usage (from the audit log)")
    log = audit.read_log()
    if log:
        statuses = Counter(r["status"] for r in log)
        rated = [r for r in log if r["feedback"]]
        c1, c2, c3 = st.columns(3)
        c1.metric("Questions asked", len(log))
        c2.metric("Abstained / restricted",
                  int(statuses.get("abstained", 0) + statuses.get("restricted", 0)))
        c3.metric("Helpful (👍 rate)",
                  f"{100 * sum(r['feedback'] == 'up' for r in rated) / len(rated):.0f}%"
                  if rated else "-")
    else:
        st.write("No questions asked yet.")
