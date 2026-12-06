"""Print ``report/report.html`` to ``report/report.pdf`` with headless Edge/Chrome.

    uv run python scripts/build_report_pdf.py

Also reports the page count and the page on which the uncounted back matter
(Response to Feedback onwards) starts, to check the 4-page body limit.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HTML = PROJECT_ROOT / "report" / "report.html"
PDF = PROJECT_ROOT / "report" / "report.pdf"

CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
]


def find_browser():
    """Return the path of a Chromium-based browser, or exit with a message."""
    for name in ("msedge", "google-chrome", "chromium", "chrome"):
        found = shutil.which(name)
        if found:
            return found
    for path in CANDIDATES:
        if Path(path).exists():
            return path
    sys.exit("No Edge/Chrome found; open report/report.html in a browser and print to PDF.")


def main():
    browser = find_browser()
    subprocess.run(
        [browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
         f"--print-to-pdf={PDF}", HTML.resolve().as_uri()],
        check=True, capture_output=True,
    )
    from pypdf import PdfReader

    pages = PdfReader(PDF).pages
    back = next((i + 1 for i, page in enumerate(pages) if "Response to Feedback" in (page.extract_text() or "")), None)
    print(f"wrote {PDF.relative_to(PROJECT_ROOT)}: {len(pages)} pages; back matter starts on page {back} "
          f"(body = {back - 1 if back else '?'} pages, limit 4)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
