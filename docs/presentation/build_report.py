"""Print the Chinese paper Markdown with its original linked figures."""

from __future__ import annotations

import base64
import html
import mimetypes
import re
import subprocess
import time
from pathlib import Path
from urllib.parse import unquote

import markdown
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "docs/presentation/CLEAVE_TECHNICAL_REPORT_CN.md"
OUTPUT = REPORT.with_suffix(".html")
PDF = REPORT.with_suffix(".pdf")
BUILD = ROOT / "tmp/report-render"
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

STYLE = r"""
@page {
  size: A4;
  margin: 15mm;
  @top-left {content: "CLEAVE / WEAVE"; font: 8pt Arial; color: #64748b;}
  @top-right {content: "中文研究论文"; font: 8pt "Microsoft YaHei"; color: #64748b;}
  @bottom-center {content: counter(page); font: 9pt Arial; color: #475569;}
}
* {box-sizing: border-box;}
html {font-size: 10.5pt;}
body {
  margin: 0;
  color: #1e293b;
  font-family: "Microsoft YaHei", "Noto Sans SC", sans-serif;
  line-height: 1.55;
}
h1,h2,h3,h4 {color: #17364b; line-height: 1.4; break-after: avoid;}
h1 {font-size: 20pt; text-align: center; margin: 2mm 0 7mm;}
h2 {font-size: 14pt; margin: 6mm 0 3mm;}
h3 {font-size: 11.5pt; margin: 4.5mm 0 2mm;}
h4 {font-size: 10.5pt; margin: 3mm 0 1.5mm;}
p {text-align: justify; margin: 0 0 2mm; orphans: 3; widows: 3;}
strong {font-weight: 700;}
a {color: #126d79; text-decoration: none; overflow-wrap: anywhere;}
ul,ol {padding-left: 6mm; margin: 2.5mm 0 3.5mm;}
li {margin: 0 0 1.5mm;}
figure {margin: 4mm 0 4.5mm; break-inside: avoid;}
figure img {display: block; width: 100%; max-height: 185mm; object-fit: contain;}
figcaption {font-size: 9pt; line-height: 1.5; text-align: justify; margin-top: 2mm; color: #334155;}
img {max-width: 100%; height: auto;}
table {width: 100%; border-collapse: collapse; margin: 3mm 0 4mm; font-size: 8.8pt; line-height: 1.5; break-inside: avoid;}
thead {display: table-header-group;}
tr {break-inside: avoid;}
th,td {padding: 1.8mm 2mm; border-bottom: .5pt solid #d5dfe5; vertical-align: top;}
th {text-align: left; background: #edf3f5; color: #17364b;}
td {overflow-wrap: anywhere;}
code {font-family: Consolas, "Microsoft YaHei", monospace; font-size: 9pt; overflow-wrap: anywhere;}
pre {padding: 3mm; background: #f1f5f7; white-space: pre-wrap; break-inside: avoid; line-height: 1.5;}
blockquote {margin: 3mm 0; padding-left: 4mm; border-left: 2pt solid #b6cbd3;}
hr {border: 0; border-top: .5pt solid #d5dfe5; margin: 4mm 0;}
.reference {font-size: 8.5pt; line-height: 1.35; margin-bottom: 1.5mm; text-align: left;}
.shanshui {break-before: page; break-after: page;}
.ablation-start {break-before: page;}
.shanshui figure img {width: auto; max-height: 83mm; margin: auto;}
@media screen {
  body {background: #e9eef1; padding: 10mm;}
  main {max-width: 210mm; margin: auto; padding: 15mm; background: white; box-shadow: 0 2px 14px #17364b18;}
}
"""


def build_html() -> None:
    rendered = markdown.markdown(REPORT.read_text(encoding="utf-8"), extensions=["tables", "fenced_code"])
    soup = BeautifulSoup(rendered, "html.parser")
    title = soup.h1.get_text(" ", strip=True)
    soup.find("h3", string="4.3 新消融结果与双卡执行状态")["class"] = "ablation-start"
    for paragraph in soup.find_all("p"):
        if re.match(r"^\[\d+\]", paragraph.get_text(strip=True)):
            paragraph["class"] = "reference"
    for image in soup.find_all("img"):
        source = (REPORT.parent / unquote(image["src"])).resolve()
        mime = mimetypes.guess_type(source.name)[0]
        assert mime and mime.startswith("image/"), source
        image["src"] = f"data:{mime};base64,{base64.b64encode(source.read_bytes()).decode('ascii')}"
        paragraph = image.parent
        if paragraph.name != "p" or paragraph.get_text(strip=True) or len(paragraph.find_all("img")) != 1:
            continue
        paragraph.name = "figure"
        following = paragraph.find_next_sibling()
        caption = soup.new_tag("figcaption")
        if following and following.name == "p" and re.match(r"^图\s*\d", following.get_text(strip=True)):
            caption.extend(list(following.contents))
            following.decompose()
        else:
            caption.string = image["alt"]
        paragraph.append(caption)
    heading = soup.find("h3", string="5.1 山水图像对比")
    section = soup.new_tag("section", attrs={"class": "shanshui"})
    heading.insert_before(section)
    element = heading
    while element and element.name != "h2":
        following = element.next_sibling
        section.append(element.extract())
        element = following
    document = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><style>{STYLE}</style></head>
<body><main>{soup}</main></body></html>"""
    OUTPUT.write_text(document, encoding="utf-8")


def main() -> None:
    BUILD.mkdir(parents=True, exist_ok=True)
    build_html()
    draft = BUILD / f"paper-{time.time_ns()}.pdf"
    result = subprocess.run(
        [
            str(EDGE), "--headless=new", "--disable-gpu", "--disable-extensions",
            "--no-first-run", "--no-default-browser-check", "--no-pdf-header-footer",
            f"--print-to-pdf={draft}", OUTPUT.as_uri(),
        ],
        capture_output=True, text=True, check=True,
    )
    for _ in range(120):
        if draft.exists() and draft.stat().st_size > 10000:
            break
        time.sleep(0.25)
    assert draft.is_file() and draft.stat().st_size > 10000, result.stderr
    PDF.write_bytes(draft.read_bytes())
    print(OUTPUT)
    print(PDF)


if __name__ == "__main__":
    main()
