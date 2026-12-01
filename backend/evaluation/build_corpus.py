"""
Build the evaluation corpus: four small, realistic company documents in
different formats, so retrieval is evaluated across PDF, DOCX, XLSX and TXT.

    cd backend
    python evaluation/build_corpus.py      # writes evaluation/corpus/*

The content is fictional ("Northwind Labs"). Several pages/sections mix
topics on purpose: that is where chunk size matters (Phase H experiment).
The questions about these files live in sample_eval_set.json.
"""

from pathlib import Path

import docx
import openpyxl
import pymupdf

CORPUS = Path(__file__).resolve().parent / "corpus"

HANDBOOK_PAGES = [
    (
        "Welcome to Northwind Labs",
        "This handbook explains the policies that apply to all employees of Northwind Labs. "
        "It is reviewed every January by the People team. If anything in it is unclear, "
        "contact your line manager or write to people@northwind.example. "
        "New employees complete a two-week onboarding programme and are assigned a buddy "
        "from another team for their first three months.",
    ),
    (
        "Working Hours and Remote Work",
        "Standard working hours are 37.5 hours per week. Core hours are 10:00 to 15:00, "
        "when everyone is expected to be available for meetings. "
        "Employees may work from home up to three days per week, subject to manager approval. "
        "Fully remote work requires a written agreement signed by the department head. "
        "Overtime must be agreed in advance and is compensated with time off in lieu.",
    ),
    (
        "Annual Leave",
        "Full-time employees are entitled to 27 days of paid annual leave per calendar year, "
        "in addition to public holidays. Part-time employees receive a pro-rata entitlement. "
        "Up to five unused days may be carried over into the following year; any remaining "
        "days expire on 31 March. Leave requests must be submitted through the HR portal at "
        "least two weeks in advance, and managers respond within three working days.",
    ),
    (
        "Sick Leave and Parental Leave",
        "If you are ill, notify your line manager before 09:30 on the first day of absence. "
        "A medical certificate is required from the fourth consecutive day of sickness. "
        "Birth parents receive 26 weeks of parental leave at full pay. "
        "The second parent receives 6 weeks of paid parental leave, which can be taken "
        "at any time within the first year after the birth or adoption.",
    ),
    (
        "Expenses and Business Travel",
        "Business expenses are reimbursed when submitted in the expense tool within 30 days, "
        "together with an itemised receipt. Train travel is booked in standard class; "
        "first class is only allowed for journeys longer than four hours. "
        "Flights must be booked through the travel desk at least 14 days before departure. "
        "The daily meal allowance during business travel is 45 euros.",
    ),
    (
        "Code of Conduct",
        "Employees must declare any conflict of interest to the compliance team. "
        "Gifts from suppliers worth more than 50 euros must be refused or reported. "
        "Harassment and discrimination of any kind are not tolerated and can be reported "
        "anonymously through the ethics hotline. "
        "Breaches of this code may lead to disciplinary action, up to and including dismissal.",
    ),
]

IT_GUIDE = [
    ("Passwords", [
        "Passwords must be at least 14 characters long and must not reuse any of your last ten passwords.",
        "Use the company password manager to generate and store passwords; never write them down.",
    ]),
    ("Multi-Factor Authentication", [
        "Multi-factor authentication is mandatory for email, the VPN and all cloud applications.",
        "Use the authenticator app; SMS codes are only accepted as a temporary fallback.",
    ]),
    ("Laptops and Equipment", [
        "Laptops are replaced every four years, or earlier if a repair costs more than half the value of the device.",
        "A lost or stolen laptop must be reported to the IT service desk within one hour so it can be wiped remotely.",
    ]),
    ("Phishing", [
        "Suspicious emails must be reported with the Report Phishing button in the mail client, not forwarded.",
        "IT will never ask you for your password by email or phone.",
    ]),
    ("VPN and Remote Access", [
        "The VPN must be used on public Wi-Fi networks such as hotels, trains and cafes.",
        "The IT service desk is available on weekdays from 08:00 to 18:00 on extension 4357.",
    ]),
]

BENEFITS_ROWS = [
    ["Benefit", "Eligibility", "Amount", "Notes"],
    ["Pension contribution", "All employees", "8% of salary", "Employer contribution, matched up to 4% extra"],
    ["Health insurance", "All employees", "Fully covered", "Includes dental and vision"],
    ["Learning budget", "After probation", "1500 euros per year", "Courses, books and conferences"],
    ["Gym subsidy", "All employees", "40 euros per month", "Any gym or fitness app"],
    ["Bike lease", "Permanent contracts", "Up to 3000 euros", "Repaid through gross salary over 36 months"],
]

HOLIDAY_ROWS = [
    ["Holiday", "Date"],
    ["New Year's Day", "2026-01-01"],
    ["Company Day (office closed)", "2026-06-12"],
    ["Christmas Day", "2026-12-25"],
]

OFFICE_GUIDE = """Office Guide

The Northwind Labs office is open from 07:00 to 20:00 on weekdays. Outside these hours, entry requires a badge with after-hours access.

Parking

The underground car park has 40 spaces, allocated on a first-come basis. Electric vehicle charging points are on level -1 and are free for employees. Visitor parking must be booked at reception one day in advance.

Visitors

All visitors sign in at reception and must be accompanied by their host at all times. Visitor badges must be returned when leaving the building.

Kitchen and Facilities

Coffee, tea and fruit are free for everyone. Please empty the dishwasher when it is clean. Meeting rooms are booked through the calendar and should be released if a meeting is cancelled.

Fire Safety

In case of a fire alarm, leave by the nearest stairway and gather at the assembly point in the park across the street. Do not use the lifts. Fire wardens wear yellow vests.
"""


def build_pdf(path: Path) -> None:
    document = pymupdf.open()
    for title, body in HANDBOOK_PAGES:
        page = document.new_page()
        page.insert_text((72, 80), title, fontsize=16)
        # insert_textbox wraps the text like a real PDF, so Phase 3's line re-joining is exercised.
        page.insert_textbox(pymupdf.Rect(72, 100, 523, 760), body, fontsize=11)
    document.set_metadata({"title": "Northwind Labs Employee Handbook 2026"})
    document.save(path)


def build_docx(path: Path) -> None:
    document = docx.Document()
    document.add_heading("Northwind Labs IT Security Guide", level=0)
    for heading, paragraphs in IT_GUIDE:
        document.add_heading(heading, level=1)
        for paragraph in paragraphs:
            document.add_paragraph(paragraph)
    document.save(path)


def build_xlsx(path: Path) -> None:
    workbook = openpyxl.Workbook()
    benefits = workbook.active
    benefits.title = "Benefits"
    for row in BENEFITS_ROWS:
        benefits.append(row)
    holidays = workbook.create_sheet("Holidays")
    for row in HOLIDAY_ROWS:
        holidays.append(row)
    workbook.save(path)


def main() -> None:
    CORPUS.mkdir(parents=True, exist_ok=True)
    build_pdf(CORPUS / "employee_handbook.pdf")
    build_docx(CORPUS / "it_security_guide.docx")
    build_xlsx(CORPUS / "benefits_2026.xlsx")
    (CORPUS / "office_guide.txt").write_text(OFFICE_GUIDE, encoding="utf-8")
    for path in sorted(CORPUS.iterdir()):
        print(f"{path.name:28} {path.stat().st_size:>7} bytes")


if __name__ == "__main__":
    main()
