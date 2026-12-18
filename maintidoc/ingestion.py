"""PDF ingestion: layout-aware extraction of prose, tables (whole + per row) and figures.

Handles both compact training manuals (e.g. SAN-LAB 2000) and large real
manufacturer manuals (e.g. 146-page Dell PowerVault ME5 Owner's Manual) with:
- margin-based running header/footer stripping,
- TOC and embedded eval-question table exclusion (`searchable=False`),
- figure caption + numbered callout legend attachment (`FIG-01`, `Figure 14.`, ...),
- multi-page continuation table (`(suite)`) merging and sparse/merged key-column forward-fill,
- paragraph-bounded chunking for long prose procedures.
"""

from __future__ import annotations

import io
import re
from dataclasses import asdict, dataclass, field
from typing import Any

import pymupdf
from PIL import Image

from .text import clean_whitespace, fold, references

FIGURE_CAPTION = re.compile(
    r"^\s*(?:(FIG-\d{1,3})|(?:Figure|Fig\.?|Sch[eé]ma)\s+(\d{1,3}))\s*[\.:–-]\s*(.*)$",
    re.IGNORECASE,
)
TABLE_CAPTION = re.compile(r"^\s*(Tableau|Table)\s+(\d{1,3})\s*[\.:–-]\s*(.*)$", re.IGNORECASE)
LEGEND_LINE = re.compile(r"^\s*\d{1,2}\.?\s+\S+")
FOOTER = re.compile(r"(SAN-MAN-\d+\s*\|.*Manuel|^Page \d+$)", re.IGNORECASE)
EXCLUDED_SECTIONS = (
    re.compile(r"jeu de questions", re.IGNORECASE),
    re.compile(r"^table des matieres$", re.IGNORECASE),
    re.compile(r"^table of contents$", re.IGNORECASE),
)
EVAL_TABLE_HEADER = ("id", "question", "source attendue")
MIN_IMAGE_SIDE = (120, 85)
MAX_IMAGE_SIDE = 1600
MAX_PROSE_CHARS = 1500
PROSE_OVERLAP_CHARS = 150
WHOLE_TABLE_MAX_ROWS = 18


@dataclass
class Evidence:
    id: str
    page: int
    kind: str  # text | table | table_row | figure
    section: str
    label: str
    text: str  # content used for embeddings / lexical search
    display: str  # content shown to the user and the LLM
    refs: list[str] = field(default_factory=list)
    parent_id: str | None = None
    image_path: str | None = None
    searchable: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Evidence":
        return cls(**{k: data.get(k) for k in cls.__dataclass_fields__ if k in data})


@dataclass
class ParsedDocument:
    records: list[Evidence]
    figure_images: dict[str, bytes]  # evidence_id -> PNG bytes
    eval_questions: list[dict[str, str]]
    page_count: int


def _is_excluded(section: str) -> bool:
    folded = fold(section)
    return any(p.search(folded) for p in EXCLUDED_SECTIONS)


def _inside(bbox, rects) -> bool:
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return any(r[0] - 2 <= cx <= r[2] + 2 and r[1] - 2 <= cy <= r[3] + 2 for r in rects)


def _png(data: bytes) -> tuple[bytes, int, int] | None:
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        return None
    if image.width < MIN_IMAGE_SIDE[0] or image.height < MIN_IMAGE_SIDE[1]:
        return None
    image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue(), image.width, image.height


def _markdown_table(rows: list[list[str]]) -> str:
    header, *body = rows
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in body]
    return "\n".join(lines)


def _split_prose(text: str) -> list[str]:
    if len(text) <= MAX_PROSE_CHARS:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + MAX_PROSE_CHARS)
        if end < len(text):
            cut = text.rfind(". ", start + MAX_PROSE_CHARS // 2, end)
            if cut != -1:
                end = cut + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(start + 1, end - PROSE_OVERLAP_CHARS)
    return chunks


def _unique_id(base: str, used: set[str]) -> str:
    if base not in used:
        used.add(base)
        return base
    suffix = 2
    while f"{base}-{suffix}" in used:
        suffix += 1
    candidate = f"{base}-{suffix}"
    used.add(candidate)
    return candidate


def parse_pdf(data: bytes, *, document_name: str) -> ParsedDocument:
    doc = pymupdf.open(stream=data, filetype="pdf")
    records: list[Evidence] = []
    figures: dict[str, bytes] = {}
    eval_questions: list[dict[str, str]] = []
    used_ids: set[str] = set()
    section = ""

    # Track multi-page continuation tables (e.g., "Tableau 28 ... (suite)")
    active_table_key: str | None = None
    active_table_caption: str = ""
    active_table_last_row: Evidence | None = None
    active_table_last_vals: list[str] = []
    active_table_row_counter: int = 0

    try:
        for page_index, page in enumerate(doc):
            p = page_index + 1
            page_h = float(page.rect.height)
            footer_y = page_h - 55.0
            tables = page.find_tables().tables
            table_rects = [t.bbox for t in tables]

            items: list[tuple] = []
            for block in page.get_text("dict", sort=True)["blocks"]:
                if block["type"] == 1:
                    if not _inside(block["bbox"], table_rects):
                        items.append(("image", block["bbox"][1], block))
                    continue
                if _inside(block["bbox"], table_rects):
                    continue
                for line in block["lines"]:
                    y0 = line["bbox"][1]
                    text = "".join(span["text"] for span in line["spans"]).strip()
                    if not text or y0 > footer_y or FOOTER.search(text):
                        continue
                    span = max(line["spans"], key=lambda s: len(s["text"]))
                    bold = bool(span["flags"] & 16) or "Bold" in span["font"]
                    # Ignore decorative chapter-number banners ("1", "2", "A") at top of page
                    if y0 < 85 and span["size"] >= 22 and len(text) <= 2:
                        continue
                    if FIGURE_CAPTION.match(text):
                        items.append(("line", y0, text))
                    elif TABLE_CAPTION.match(text):
                        items.append(("table_caption", y0, text))
                    elif span["size"] >= 14.5:
                        items.append(("heading", y0, text, 1))
                    elif (bold and span["size"] >= 10) or span["size"] >= 13.0:
                        items.append(("heading", y0, text, 2))
                    else:
                        items.append(("line", y0, text))
            for table in tables:
                items.append(("table", table.bbox[1], table))
            items.sort(key=lambda item: item[1])

            subsection = ""
            body: list[str] = []
            text_count = table_count = image_count = 0
            pending_figure: Evidence | None = None
            pending_figure_y: list[float] = [0.0]
            pending_table_caption: str | None = None

            def flush_prose():
                nonlocal body, text_count
                content = clean_whitespace(" ".join(body))
                body = []
                if len(content) < 25:
                    return
                heading = " > ".join(h for h in (section, subsection) if h)
                searchable = not _is_excluded(section)
                for chunk in _split_prose(content):
                    text_count += 1
                    rec_id = _unique_id(f"P{p:02d}-TXT{text_count}", used_ids)
                    records.append(Evidence(
                        id=rec_id, page=p, kind="text", section=heading or f"Page {p}",
                        label=f"{subsection or section or 'Texte'} (p. {p})",
                        text=f"{heading}\n{chunk}" if heading else chunk,
                        display=chunk,
                        refs=sorted(references(chunk)),
                        searchable=searchable,
                    ))

            for item in items:
                kind = item[0]
                if kind == "heading":
                    flush_prose()
                    pending_figure = None
                    pending_table_caption = None
                    if item[3] == 1:
                        section, subsection = clean_whitespace(item[2]), ""
                    else:
                        subsection = clean_whitespace(item[2])
                elif kind == "table_caption":
                    flush_prose()
                    pending_figure = None
                    pending_table_caption = clean_whitespace(item[2])
                elif kind == "line":
                    line_y, line_txt = item[1], item[2]
                    caption = FIGURE_CAPTION.match(line_txt)
                    if caption and pending_figure is not None:
                        flush_prose()
                        if caption.group(1):
                            raw_fig_id = caption.group(1).upper()
                        else:
                            raw_fig_id = f"FIG-{int(caption.group(2)):02d}"
                        old_id = pending_figure.id
                        new_id = _unique_id(raw_fig_id, used_ids)
                        used_ids.discard(old_id)
                        pending_figure.id = new_id
                        pending_figure.label = f"{new_id} (p. {p})"
                        pending_figure.display = clean_whitespace(line_txt)
                        figures[new_id] = figures.pop(old_id)
                        pending_figure_y[0] = line_y
                        continue
                    # Attach caption continuation line OR numbered callout legend right below figure
                    if pending_figure is not None and pending_figure.display and not body:
                        if line_y - pending_figure_y[0] < 22:
                            pending_figure.display = clean_whitespace(pending_figure.display + " " + line_txt)
                            pending_figure_y[0] = line_y
                            continue
                        if LEGEND_LINE.match(line_txt) and line_y - pending_figure_y[0] < 45:
                            pending_figure.display = f"{pending_figure.display}\n{clean_whitespace(line_txt)}"
                            pending_figure_y[0] = line_y
                            continue
                    pending_figure = None
                    body.append(line_txt)
                elif kind == "image":
                    flush_prose()
                    block = item[2]
                    converted = _png(block.get("image", b""))
                    if converted is None:
                        continue
                    png, _w, _h = converted
                    image_count += 1
                    evidence_id = _unique_id(f"P{p:02d}-IMG{image_count}", used_ids)
                    figures[evidence_id] = png
                    pending_figure = Evidence(
                        id=evidence_id, page=p, kind="figure", section=section or f"Page {p}",
                        label=f"Illustration (p. {p})", text="", display="",
                        searchable=not _is_excluded(section),
                    )
                    pending_figure_y[0] = float(block["bbox"][3])
                    records.append(pending_figure)
                elif kind == "table":
                    flush_prose()
                    pending_figure = None
                    raw_rows = item[2].extract()
                    rows = [[clean_whitespace(str(v or "")) for v in row] for row in raw_rows]
                    rows = [r for r in rows if any(r)]
                    if len(rows) < 2:
                        pending_table_caption = None
                        continue
                    table_count += 1
                    header = rows[0]
                    body_rows = rows[1:]
                    if tuple(fold(h) for h in header) == EVAL_TABLE_HEADER:
                        eval_questions.extend(
                            {"id": r[0], "question": r[1], "expected": r[2]} for r in body_rows if len(r) >= 3
                        )

                    caption_text = pending_table_caption or ""
                    pending_table_caption = None
                    is_continuation = "(suite)" in fold(caption_text) or "(continued)" in fold(caption_text)
                    cap_match = TABLE_CAPTION.match(caption_text)
                    table_key = f"TAB-{int(cap_match.group(2))}" if cap_match else f"P{p:02d}-TAB{table_count}"

                    heading = " > ".join(h for h in (section, subsection) if h) or f"Page {p}"
                    searchable = not _is_excluded(section)
                    table_id = _unique_id(f"P{p:02d}-TAB{table_count}", used_ids)

                    # Determine whether we are continuing the previous page's table
                    continuing = (
                        is_continuation
                        and active_table_key == table_key
                        and active_table_last_row is not None
                        and len(active_table_last_vals) == len(header)
                    )
                    if not continuing:
                        active_table_key = table_key
                        active_table_caption = re.sub(r"\s*\(suite\)\s*", "", caption_text, flags=re.I).strip()
                        active_table_last_row = None
                        active_table_last_vals = [""] * len(header)
                        active_table_row_counter = 0

                    # Detect columns that are purely graphical (empty in every data row, e.g. icon col 0)
                    non_empty_cols = {
                        c for c in range(len(header))
                        if any(c < len(r) and r[c] for r in body_rows) or (continuing and active_table_last_vals[c])
                    }
                    # Emit whole-table record for compact non-continuation tables
                    emit_whole = (not is_continuation) and len(body_rows) <= WHOLE_TABLE_MAX_ROWS
                    table_label_prefix = active_table_caption or f"Tableau {table_count} (p. {p})"
                    if emit_whole:
                        markdown = _markdown_table(rows)
                        full_heading = f"{heading}\n{active_table_caption}".strip() if active_table_caption else heading
                        records.append(Evidence(
                            id=table_id, page=p, kind="table", section=heading,
                            label=f"{table_label_prefix} (p. {p})" if f"(p. {p})" not in table_label_prefix else table_label_prefix,
                            text=f"{full_heading}\n{markdown}", display=markdown,
                            refs=sorted(references(f"{active_table_caption} {markdown}")),
                            searchable=searchable,
                        ))

                    parent_ref = table_id if emit_whole else None
                    for row in body_rows:
                        padded = (row + [""] * len(header))[:len(header)]
                        # Pure continuation row: all non-graphical leading columns empty, only last column has text
                        leading_filled = [c for c in range(len(header) - 1) if c in non_empty_cols and padded[c]]
                        if not leading_filled and padded[-1] and active_table_last_row is not None:
                            active_table_last_row.display = f"{active_table_last_row.display} {padded[-1]}".strip()
                            active_table_last_row.text = f"{active_table_last_row.text} {padded[-1]}".strip()
                            active_table_last_row.refs = sorted(
                                set(active_table_last_row.refs) | references(padded[-1])
                            )
                            continue

                        # Forward-fill merged leading key columns (e.g. Nombre in Tableau 28, Description in Tableau 4)
                        filled = list(padded)
                        for c in range(len(header) - 1):
                            if c not in non_empty_cols:
                                continue
                            if filled[c]:
                                active_table_last_vals[c] = filled[c]
                            elif active_table_last_vals[c]:
                                # Only forward-fill if a subsequent non-empty column changed (merged parent key)
                                if any(filled[k] for k in range(c + 1, len(header))):
                                    filled[c] = active_table_last_vals[c]

                        active_table_row_counter += 1
                        pairs = "; ".join(f"{h}: {v}" for h, v in zip(header, filled) if v)
                        key_preview = next((v for v in filled if v), f"ligne {active_table_row_counter}")[:40]
                        row_id = _unique_id(f"{table_id}-R{active_table_row_counter}", used_ids)
                        prefix = f"{heading}\n{active_table_caption}".strip() if active_table_caption else heading
                        row_ev = Evidence(
                            id=row_id,
                            page=p,
                            kind="table_row",
                            section=heading,
                            label=f"{table_label_prefix} (p. {p}), « {key_preview} »",
                            text=f"{prefix}\n{pairs}",
                            display=pairs,
                            refs=sorted(references(f"{active_table_caption} {pairs}")),
                            parent_id=parent_ref,
                            searchable=searchable,
                        )
                        records.append(row_ev)
                        active_table_last_row = row_ev

            flush_prose()
        page_count = doc.page_count
    finally:
        doc.close()

    for record in records:
        if record.kind == "figure":
            fig_refs = references(record.display)
            if record.id.startswith("FIG"):
                fig_refs.add(record.id)
            record.refs = sorted(fig_refs)
            record.text = f"{record.section}\n{record.display}".strip()
            if not record.display:
                record.label = f"Illustration (p. {record.page})"
                record.display = "Illustration sans légende."
    return ParsedDocument(
        records=records,
        figure_images=figures,
        eval_questions=eval_questions,
        page_count=page_count,
    )
