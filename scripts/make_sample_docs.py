"""
make_sample_docs.py
-------------------
Creates 6 SYNTHETIC (fake) company policy documents in 3 formats
(PDF, DOCX, TXT) inside data/policies/.

Why synthetic? The problem statement says we must use only public,
synthetic or de-identified documents.

Each document starts with a small "metadata header" (title, ID, version,
date, status, access). Our ingestion code (Part 2) will read this header.

The documents are designed on purpose to test every requirement:
  - Travel Policy v1 (old, superseded) vs v2 (current)  -> FR-04, FR-05
  - Expense Guidelines has NO version/date               -> FR-04 (unknown version)
  - HR Compensation Policy is restricted                 -> FR-07
  - Nothing mentions "automatic approval of exceptions"  -> FR-06 (abstain)
"""

from pathlib import Path
from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "policies"

# ---------------------------------------------------------------------------
# Document contents.
# "header" = metadata lines. "pages" = list of pages; each page = list of
# (section heading, section text). Page breaks matter for PDF citations (p.2).
# ---------------------------------------------------------------------------
DOCS = [
    {
        "file": "travel_policy_v1.pdf",
        "header": {
            "Document": "Travel Policy",
            "Document ID": "POL-TRAVEL",
            "Version": "1.0",
            "Effective Date": "2023-01-01",
            "Status": "Superseded",
            "Access": "all",
        },
        "pages": [
            [
                ("Section 1: Purpose",
                 "This policy explains how employees book business travel and claim travel expenses."),
                ("Section 2: Booking",
                 "All flights must be booked in economy class through the company travel desk."),
                ("Section 3: Daily Allowance",
                 "Employees receive a daily allowance of INR 2,000 for domestic travel."),
            ],
            [
                ("Section 4: Claims",
                 "Travel expense claims must be submitted within 30 days of trip completion. "
                 "Original receipts are required for every expense. Claims need manager approval."),
            ],
        ],
    },
    {
        "file": "travel_policy_v2.pdf",
        "header": {
            "Document": "Travel Policy",
            "Document ID": "POL-TRAVEL",
            "Version": "2.0",
            "Effective Date": "2024-04-01",
            "Status": "Approved",
            "Access": "all",
        },
        "pages": [
            [
                ("Section 1: Purpose",
                 "This policy explains how employees book business travel and claim travel expenses. "
                 "It replaces Travel Policy version 1.0."),
                ("Section 2: Booking",
                 "Flights shorter than 6 hours must be booked in economy class through the company travel desk. "
                 "Business class is allowed for flights longer than 6 hours with Vice President approval."),
                ("Section 3: Daily Allowance",
                 "Employees receive a daily allowance of INR 2,500 for domestic travel and USD 75 for international travel."),
            ],
            [
                ("Section 4: Claims",
                 "Travel expense claims must be submitted within 15 days of trip completion. "
                 "Receipts are required for any single expense above INR 500. Claims need manager approval."),
                ("Section 5: Cancellations",
                 "Employees must inform the travel desk at least 24 hours before cancelling a booked trip."),
            ],
        ],
    },
    {
        "file": "leave_policy.docx",
        "header": {
            "Document": "Leave Policy",
            "Document ID": "POL-LEAVE",
            "Version": "1.2",
            "Effective Date": "2024-01-01",
            "Status": "Approved",
            "Access": "all",
        },
        "pages": [[
            ("Section 1: Annual Leave",
             "Every full-time employee gets 18 days of paid annual leave per calendar year. "
             "A maximum of 10 unused days can be carried forward to the next year."),
            ("Section 2: Sick Leave",
             "Employees get 12 days of paid sick leave per year. "
             "A medical certificate is required for sick leave longer than 2 consecutive days."),
            ("Section 3: Applying for Leave",
             "Annual leave must be applied for at least 7 days in advance through the HR portal."),
            ("Section 4: Parental Leave",
             "Maternity leave is 26 weeks. Paternity leave is 10 working days."),
        ]],
    },
    {
        "file": "it_security_policy.txt",
        "header": {
            "Document": "IT Security Policy",
            "Document ID": "POL-ITSEC",
            "Version": "3.1",
            "Effective Date": "2024-06-15",
            "Status": "Approved",
            "Access": "all",
        },
        "pages": [[
            ("Section 1: Passwords",
             "Passwords must be at least 12 characters long and must be changed every 90 days."),
            ("Section 2: Multi-Factor Authentication",
             "Multi-factor authentication is mandatory for email, VPN and all cloud applications."),
            ("Section 3: Devices",
             "Laptops must lock automatically after 5 minutes of inactivity. "
             "USB storage devices are not allowed without written approval from the IT Security team."),
            ("Section 4: Incident Reporting",
             "Any security incident or suspected phishing email must be reported to the IT Security team within 24 hours."),
        ]],
    },
    {
        # NOTE: no Version and no Effective Date on purpose -> tests FR-04 "unknown version"
        "file": "expense_guidelines.docx",
        "header": {
            "Document": "Expense Guidelines",
            "Document ID": "GUIDE-EXPENSE",
            "Status": "Draft",
            "Access": "all",
        },
        "pages": [[
            ("Section 1: Scope",
             "These guidelines cover non-travel business expenses such as client meals and office supplies."),
            ("Section 2: Client Meals",
             "Client meal expenses are limited to INR 1,500 per person."),
            ("Section 3: Submission",
             "Non-travel expense claims should be submitted within 30 days of the expense date."),
        ]],
    },
    {
        # Restricted document -> only HR and Auditor roles may see it (FR-07)
        "file": "hr_compensation_policy.txt",
        "header": {
            "Document": "HR Compensation Policy",
            "Document ID": "POL-COMP",
            "Version": "2.0",
            "Effective Date": "2024-04-01",
            "Status": "Approved",
            "Access": "hr, auditor",
        },
        "pages": [[
            ("Section 1: Salary Bands",
             "Band L1 salary range is INR 4 to 6 lakh per year. Band L2 is INR 6 to 10 lakh per year. "
             "Band L3 is INR 10 to 18 lakh per year."),
            ("Section 2: Increments",
             "The annual increment cycle runs every April based on the performance rating."),
        ]],
    },
]


def header_lines(header: dict) -> list[str]:
    """Turn the header dict into lines like 'Version: 2.0'."""
    return [f"{key}: {value}" for key, value in header.items()]


def write_txt(doc: dict, path: Path) -> None:
    lines = header_lines(doc["header"]) + [""]
    for page in doc["pages"]:
        for heading, text in page:
            lines += [heading, text, ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_docx(doc: dict, path: Path) -> None:
    d = Document()
    for line in header_lines(doc["header"]):
        d.add_paragraph(line)
    for page in doc["pages"]:
        for heading, text in page:
            d.add_heading(heading, level=2)
            d.add_paragraph(text)
    d.save(path)


def write_pdf(doc: dict, path: Path) -> None:
    styles = getSampleStyleSheet()
    story = [Paragraph(line, styles["Normal"]) for line in header_lines(doc["header"])]
    story.append(Spacer(1, 12))
    for page_no, page in enumerate(doc["pages"]):
        if page_no > 0:
            story.append(PageBreak())  # real page break -> real page numbers
        for heading, text in page:
            story.append(Paragraph(heading, styles["Heading2"]))
            story.append(Paragraph(text, styles["Normal"]))
            story.append(Spacer(1, 8))
    SimpleDocTemplate(str(path), pagesize=A4).build(story)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    writers = {".txt": write_txt, ".docx": write_docx, ".pdf": write_pdf}
    for doc in DOCS:
        path = OUT_DIR / doc["file"]
        writers[path.suffix](doc, path)
        print(f"Created {path.relative_to(OUT_DIR.parent.parent)}")


if __name__ == "__main__":
    main()