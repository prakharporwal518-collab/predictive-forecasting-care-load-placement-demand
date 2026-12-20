"""Turn the Markdown reports into PDF. Needs pandoc and Playwright's Chromium."""
import subprocess
from pathlib import Path

from playwright.sync_api import sync_playwright

REPORTS = Path(__file__).resolve().parents[1] / "reports"
CSS = """<style>
body{font:11pt/1.5 Georgia,'Liberation Serif',serif;color:#1f2430;max-width:none;margin:0;padding:0}
h1,h2,h3,table,.subtitle,.author,.date,figcaption{font-family:'Liberation Sans',Arial,sans-serif}
header{margin-bottom:14pt}h1.title{font-size:20pt;line-height:1.25;margin:0 0 4pt;text-align:left}
.subtitle,.author,.date{margin:2pt 0;color:#55534c;font-size:10.5pt;text-align:left}
h2{font-size:14pt;color:#1d5aa6;margin:18pt 0 6pt;break-after:avoid}h3{font-size:11.5pt;margin:12pt 0 4pt;break-after:avoid}
table{border-collapse:collapse;width:100%;font-size:9.5pt;margin:8pt 0;break-inside:avoid;display:table}
th{text-align:left;border-bottom:1.5pt solid #1d5aa6;padding:4pt 6pt}td{border-bottom:.5pt solid #d8d6cf;padding:4pt 6pt;text-align:left}
img{max-width:100%;max-height:105mm;display:block;margin:auto}figure{margin:10pt 0;break-inside:avoid}figcaption{font-size:9pt;color:#55534c;margin-top:3pt}
.abstract{background:#f1f5fa;padding:8pt 12pt;font-size:10.5pt}p,li{orphans:3;widows:3}
</style>"""


def main():
    with sync_playwright() as p:
        page = p.chromium.launch().new_page()
        for md in REPORTS.glob("*.md"):
            html = REPORTS / f"_{md.stem}.html"
            subprocess.run(["pandoc", md, "-s", "-t", "html5", "--metadata", "lang=en", "-o", html], check=True)
            html.write_text(html.read_text().replace("</head>", CSS + "</head>"))
            page.goto(html.as_uri())
            page.pdf(path=REPORTS / f"{md.stem}.pdf", format="A4", display_header_footer=True,
                     margin=dict(top="18mm", bottom="18mm", left="18mm", right="18mm"), header_template="<span></span>",
                     footer_template="<div style='font-size:8px;width:100%;text-align:center;color:#777'>"
                                     "<span class='pageNumber'></span> / <span class='totalPages'></span></div>")
            html.unlink()


if __name__ == "__main__":
    main()
