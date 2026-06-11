"""Optional extra — render the strategy memo (markdown) to a styled PDF.

Pure-Python (reportlab) so it works offline with no pandoc / wkhtmltopdf / system
libraries. Parses the subset of markdown the memo uses (H1/H2, **bold**, *italic*,
tables, bullets, rules) and appends a one-page figure appendix.

Run:  python -m src.reporting.export_pdf   (after generate_memo + viz)
"""
from __future__ import annotations

import html
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (HRFlowable, Image, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

from src.utils import get_logger, load_config

log = get_logger("reporting.pdf")


def _inline(text: str) -> str:
    """Escape XML then re-apply bold/italic as reportlab mini-markup."""
    text = html.escape(text, quote=False)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<i>\1</i>", text)
    text = text.replace("`", "")
    return text


def build_styles():
    ss = getSampleStyleSheet()
    return {
        "h1": ParagraphStyle("h1", parent=ss["Title"], fontSize=18, spaceAfter=6,
                             textColor=colors.HexColor("#08306b")),
        "h2": ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12.5,
                             spaceBefore=10, spaceAfter=4,
                             textColor=colors.HexColor("#08519c")),
        "body": ParagraphStyle("body", parent=ss["BodyText"], fontSize=9.5,
                               leading=13, spaceAfter=4),
        "bullet": ParagraphStyle("bullet", parent=ss["BodyText"], fontSize=9.5,
                                 leading=13, leftIndent=12, spaceAfter=2,
                                 bulletIndent=2),
        "small": ParagraphStyle("small", parent=ss["BodyText"], fontSize=8,
                                textColor=colors.grey),
        "cell": ParagraphStyle("cell", parent=ss["BodyText"], fontSize=8, leading=10),
        "cellh": ParagraphStyle("cellh", parent=ss["BodyText"], fontSize=8,
                                leading=10, textColor=colors.white),
    }


def parse_markdown(md: str, S: dict):
    """Convert the memo markdown into a list of reportlab flowables."""
    flow = []
    lines = md.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i].rstrip()
        if not ln.strip():
            i += 1
            continue
        # table block
        if ln.lstrip().startswith("|"):
            block = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                block.append(lines[i]); i += 1
            flow.append(_table(block, S)); flow.append(Spacer(1, 6))
            continue
        if ln.startswith("# "):
            flow.append(Paragraph(_inline(ln[2:]), S["h1"]))
        elif ln.startswith("## "):
            flow.append(Paragraph(_inline(ln[3:]), S["h2"]))
        elif ln.startswith("---"):
            flow.append(HRFlowable(width="100%", color=colors.HexColor("#bbbbbb"),
                                   spaceBefore=4, spaceAfter=6))
        elif ln.startswith("- "):
            flow.append(Paragraph(_inline(ln[2:]), S["bullet"], bulletText="•"))
        elif ln.startswith("*") and ln.endswith("*") and ln.count("*") == 2:
            flow.append(Paragraph(_inline(ln), S["small"]))
        else:
            style = S["small"] if ln.startswith("*") else S["body"]
            flow.append(Paragraph(_inline(ln), style))
        i += 1
    return flow


def _table(block, S):
    rows = []
    for r in block:
        cells = [c.strip() for c in r.strip().strip("|").split("|")]
        if all(set(c) <= set("-: ") for c in cells):   # separator row
            continue
        rows.append(cells)
    header, body = rows[0], rows[1:]
    data = [[Paragraph(_inline(c), S["cellh"]) for c in header]]
    data += [[Paragraph(_inline(c), S["cell"]) for c in r] for r in body]
    t = Table(data, repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2171b5")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3f8")]),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cccccc")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def figure_appendix(fig_dir, S):
    figs = [
        ("model_comparison_full.png", "ETA benchmark: OSRM vs baseline vs node2vec vs GraphSAGE"),
        ("shap_grouped_importance.png", "SHAP — what drives the ETA prediction"),
        ("top_bottleneck_hubs.png", "Top bottleneck hubs by composite score"),
        ("geo_network_static.png", "Network geography with bottleneck hubs"),
        ("route_decision_matrix.png", "FTL vs Carting decision framework"),
    ]
    flow = [PageBreak(), Paragraph("Appendix — Supporting Figures", S["h1"])]
    for fname, cap in figs:
        p = Path(fig_dir) / fname
        if not p.exists():
            continue
        flow.append(Paragraph(_inline(cap), S["h2"]))
        flow.append(Image(str(p), width=15 * cm, height=15 * cm * 0.62,
                          kind="proportional"))
        flow.append(Spacer(1, 10))
    return flow


def main() -> None:
    cfg = load_config()
    md = Path(f"{cfg['paths']['reports_dir']}/strategy_memo.md").read_text()
    S = build_styles()
    flow = parse_markdown(md, S) + figure_appendix(cfg["paths"]["figures_dir"], S)
    out = f"{cfg['paths']['reports_dir']}/strategy_memo.pdf"
    doc = SimpleDocTemplate(out, pagesize=A4, topMargin=1.4 * cm, bottomMargin=1.4 * cm,
                            leftMargin=1.6 * cm, rightMargin=1.6 * cm,
                            title="Network Operations Strategy Memo")
    doc.build(flow)
    log.info("Wrote %s", out)


if __name__ == "__main__":
    main()
