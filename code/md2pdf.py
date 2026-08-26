"""md2pdf.py - Convert results_section4.md to PDF with embedded figures."""

import re
from pathlib import Path
from fpdf import FPDF


def main():
    md_path = Path(r"c:\Users\hp\Desktop\BTP Project - 2\outputs\results\results_section4.md")
    out_pdf = md_path.with_suffix(".pdf")

    text = md_path.read_text(encoding="utf-8")

    class PDF(FPDF):
        def footer(self):
            self.set_y(-15)
            self.set_font("Helvetica", "I", 8)
            self.cell(0, 10, f"Page {self.page_no()}", align="C")

    pdf = PDF()
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()
    pdf.set_font("Helvetica", "", 10)

    pw = pdf.w - pdf.l_margin - pdf.r_margin  # printable width

    lines = text.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]

        # LaTeX display equations - render as monospace text
        if line.strip().startswith("$$"):
            pdf.set_font("Courier", "I", 9)
            eq = line.strip()
            if eq == "$$" or (eq.startswith("$$") and not eq.endswith("$$")):
                i += 1
                while i < len(lines) and "$$" not in lines[i]:
                    eq += " " + lines[i].strip()
                    i += 1
                if i < len(lines):
                    eq += " " + lines[i].strip()
            eq = eq.replace("$$", "").strip()
            pdf.multi_cell(0, 6, eq)
            pdf.set_font("Helvetica", "", 10)
            i += 1
            continue

        # Images
        img_match = re.search(r"!\[.*?\]\((.*?)\)", line)
        if img_match:
            img_rel = img_match.group(1)
            img_path = md_path.parent / img_rel
            if img_path.exists():
                pdf.ln(3)
                pdf.image(str(img_path), w=pw)
                pdf.ln(3)
            i += 1
            continue

        # H1
        if line.startswith("# "):
            pdf.ln(5)
            pdf.set_font("Helvetica", "B", 16)
            pdf.cell(0, 10, line.lstrip("# ").strip(), new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 10)
            i += 1
            continue

        # H2
        if line.startswith("## "):
            pdf.ln(4)
            pdf.set_font("Helvetica", "B", 13)
            pdf.cell(0, 8, line.lstrip("# ").strip(), new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 10)
            i += 1
            continue

        # H3
        if line.startswith("### "):
            pdf.ln(3)
            pdf.set_font("Helvetica", "B", 11)
            pdf.cell(0, 7, line.lstrip("# ").strip(), new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 10)
            i += 1
            continue

        # Tables
        if "|" in line and i + 1 < len(lines) and "---" in lines[i + 1]:
            pdf.ln(2)
            table_rows = []
            while i < len(lines) and "|" in lines[i]:
                cells = [c.strip() for c in lines[i].split("|") if c.strip()]
                # Skip separator rows
                if not all(set(c) <= set("-: ") for c in cells):
                    table_rows.append(cells)
                i += 1
            if table_rows:
                n_cols = len(table_rows[0])
                col_w = pw / n_cols
                # Header row
                pdf.set_font("Helvetica", "B", 9)
                for c in table_rows[0]:
                    clean = _strip_md(c)
                    pdf.cell(col_w, 6, clean, border=1, align="C")
                pdf.ln()
                # Data rows
                pdf.set_font("Helvetica", "", 9)
                for row in table_rows[1:]:
                    for c in row:
                        clean = _strip_md(c)
                        pdf.cell(col_w, 6, clean, border=1, align="C")
                    pdf.ln()
            pdf.ln(2)
            pdf.set_font("Helvetica", "", 10)
            continue

        # Bold-only lines
        stripped = line.strip()
        if stripped.startswith("**") and stripped.endswith("**"):
            clean = stripped.strip("*").strip()
            clean = _strip_md(clean)
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "B", 10)
            pdf.multi_cell(pw, 5, clean)
            pdf.set_font("Helvetica", "", 10)
            i += 1
            continue

        # Bullet / numbered lists
        if re.match(r"^(\d+\.|[-*])\s", stripped):
            clean = _strip_md(stripped)
            indent = 5
            pdf.cell(indent)
            pdf.multi_cell(pw - indent, 5, clean)
            i += 1
            continue

        # Regular text
        if stripped:
            clean = _strip_md(stripped)
            pdf.set_x(pdf.l_margin)  # reset x position
            pdf.multi_cell(0, 5, clean)
        else:
            pdf.ln(3)

        i += 1

    pdf.output(str(out_pdf))
    print(f"PDF saved to {out_pdf}")
    print(f"Size: {out_pdf.stat().st_size / 1024:.1f} KB")


def _strip_md(text: str) -> str:
    """Remove markdown bold/italic/inline-code/inline-math formatting and sanitize unicode."""
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"\*(.*?)\*", r"\1", text)
    text = re.sub(r"`(.*?)`", r"\1", text)
    text = re.sub(r"\$(.*?)\$", r"\1", text)
    # Replace unicode chars that latin-1 can't handle
    text = text.replace("\u2014", "--")   # em dash
    text = text.replace("\u2013", "-")    # en dash
    text = text.replace("\u2018", "'")    # left single quote
    text = text.replace("\u2019", "'")    # right single quote
    text = text.replace("\u201c", '"')    # left double quote
    text = text.replace("\u201d", '"')    # right double quote
    text = text.replace("\u2026", "...")  # ellipsis
    text = text.replace("\u00d7", "x")    # multiplication sign
    text = text.replace("\u2264", "<=")
    text = text.replace("\u2265", ">=")
    return text


if __name__ == "__main__":
    main()
