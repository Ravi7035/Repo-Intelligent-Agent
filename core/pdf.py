"""Deterministic PDF rendering for on-demand downloads.

When the user asks to "download X as PDF", the agent calls the
``download_repo_pdf`` tool, which fetches the data with the GitHub client
and renders it here. Rendering is fully deterministic (no LLM): every
value in the PDF comes from the caller-supplied data structures.

Design (professional light theme):
- Embedded Segoe UI (regular/bold/italic, Unicode) with Calibri/Arial/
  Helvetica fallbacks -- no latin-1 transliteration of content.
- Navy cover band, running header/footer, KPI cards, zebra tables with
  repeated headers, progress bars (health, languages), and caveat callouts.
- PDFs are saved to the user's ``~/Downloads`` folder (config.DOWNLOADS_DIR),
  falling back to the reports directory if the home folder is not writable.
"""
from __future__ import annotations

import os
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.config import DOWNLOADS_DIR, MAX_PDF_ROWS, REPORTS_DIR

# --------------------------------------------------------------------------
# Theme
# --------------------------------------------------------------------------

NAVY = (31, 56, 100)        # #1F3864 cover band / headings
ACCENT = (46, 117, 182)     # #2E75B6 rules / accents / bars
LIGHT_BG = (244, 247, 251)  # zebra rows / cards
CARD_BG = (242, 245, 250)
GRID = (210, 217, 226)      # light table gridlines
TEXT = (30, 30, 30)
MUTED = (90, 98, 110)
GREEN = (46, 142, 67)
AMBER = (178, 102, 0)
RATING_COLORS = {
    "Healthy": (46, 142, 67),
    "Fair": (46, 117, 182),
    "Needs attention": (178, 102, 0),
    "Inactive / at-risk": (178, 50, 50),
}

PAGE_W, PAGE_H = 595.28, 841.89  # A4 in points
MARGIN = 40
CONTENT_W = PAGE_W - 2 * MARGIN  # 515.28

# (family, [regular, bold, italic, bold-italic] file names in the fonts dir)
_FONT_CANDIDATES = [
    ("Segoe UI", ["segoeui.ttf", "segoeuib.ttf", "segoeuii.ttf", "segoeuiz.ttf"]),
    ("Calibri", ["calibri.ttf", "calibrib.ttf", "calibrii.ttf", "calibriz.ttf"]),
    ("Arial", ["arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"]),
]
_FONT_DIRS = [
    Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts",
    Path("/usr/share/fonts/truetype/dejavu"),
    Path("/usr/share/fonts/truetype"),
    Path("/Library/Fonts"),
    Path.home() / "Library" / "Fonts",
]


def _resolve_font(pdf) -> str:
    """Register an embedded TTF family on ``pdf``; return its family name.

    Falls back to the core ``helvetica`` family when no TTF is found.
    """
    for family, names in _FONT_CANDIDATES:
        for fonts_dir in _FONT_DIRS:
            paths = [fonts_dir / n for n in names]
            if all(p.is_file() for p in paths):
                styles = ["", "B", "I", "BI"]
                for style, path in zip(styles, paths):
                    pdf.add_font(family, style, str(path))
                # Symbol fallback (e.g. Segoe UI Symbol on Windows) covers
                # glyphs missing from the primary font such as ★ / emoji.
                for symbol_file in ("seguisym.ttf", "DejaVuSans.ttf", "Symbola.ttf"):
                    symbol_path = fonts_dir / symbol_file
                    if symbol_path.is_file():
                        try:
                            pdf.add_font("Segoe UI Symbol", "", str(symbol_path))
                            pdf.set_fallback_fonts(["Segoe UI Symbol"])
                        except Exception:
                            pass
                        break
                return family
    return "helvetica"


# --------------------------------------------------------------------------
# Text handling (Unicode-preserving: embedded TTFs handle full ranges)
# --------------------------------------------------------------------------

def _safe(value: Any) -> str:
    """Make a value PDF-safe: strip control chars, normalize spacing.

    Unlike the old latin-1 core-font path, Unicode characters (em dashes,
    bullets, stars) are preserved for embedded TTF rendering.
    """
    text = "" if value is None else str(value)
    text = unicodedata.normalize("NFC", text)
    text = "".join(c for c in text if c == "\t" or ord(c) >= 32)
    return text.replace("\t", " ").replace("\u00a0", " ")


def _wrap(pdf, text: str, width: float) -> list[str]:
    """Naively word-wrap ``text`` to fit ``width`` (points) in the current font."""
    words = _safe(text).split()
    if not words:
        return [""]
    lines, current = [], ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if pdf.get_string_width(candidate) <= width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [""]


# --------------------------------------------------------------------------
# PDF document
# --------------------------------------------------------------------------

def _build_pdf(title: str, meta: str, sections: list[dict]) -> bytes:
    """Render ``sections`` into a PDF byte string.

    Section schema (all keys optional except ``heading``):
      heading, lines, table{headers, rows, col_widths, aligns},
      cards[(label, value)], bars[(label, value, max)], bullets[(text, color)],
      callout[str], card_value_color
    """
    from fpdf import FPDF

    family_holder: dict[str, str] = {}

    class _Pdf(FPDF):
        def header(self):
            if self.page_no() == 1:
                return  # cover band serves as the first-page header
            self.set_xy(MARGIN, 18)
            self.set_font(family_holder.get("family", "helvetica"), "", 8)
            self.set_text_color(*MUTED)
            self.cell(300, 10, getattr(self, "doc_title", ""))
            self.cell(0, 10, "Repository Intelligence Agent", align="R")
            self.set_draw_color(*GRID)
            self.line(MARGIN, 30, PAGE_W - MARGIN, 30)
            self.set_y(40)

        def footer(self):
            if self.page_no() == 1:
                return
            self.set_y(-30)
            self.set_font(family_holder.get("family", "helvetica"), "", 8)
            self.set_text_color(*MUTED)
            self.set_draw_color(*GRID)
            self.line(MARGIN, PAGE_H - 40, PAGE_W - MARGIN, PAGE_H - 40)
            self.cell(0, 10, f"Page {self.page_no()} of {{nb}}", align="C")

    pdf = _Pdf(unit="pt", format="A4")
    pdf.alias_nb_pages()
    family_holder["family"] = _resolve_font(pdf)
    family = family_holder["family"]
    pdf.doc_title = title  # type: ignore[attr-defined]
    pdf.set_auto_page_break(auto=True, margin=50)
    pdf.set_margins(MARGIN, MARGIN, MARGIN)

    def set_font(style: str, size: float, color: tuple | None = None):
        pdf.set_font(family, style, size)
        pdf.set_text_color(*(color if color is not None else TEXT))

    def ensure_space(height: float):
        if pdf.get_y() + height > PAGE_H - 50:
            pdf.add_page()

    # -- Cover band -------------------------------------------------------
    pdf.add_page()
    pdf.set_fill_color(*NAVY)
    pdf.rect(0, 0, PAGE_W, 124, "F")
    pdf.set_fill_color(*ACCENT)
    pdf.rect(0, 124, PAGE_W, 5, "F")
    pdf.set_xy(MARGIN, 30)
    set_font("B", 22, (255, 255, 255))
    pdf.multi_cell(CONTENT_W, 26, _safe(title))
    pdf.set_xy(MARGIN, 66)
    set_font("", 11, (200, 215, 235))
    pdf.cell(CONTENT_W, 14, _safe(meta))
    pdf.set_y(152)
    set_font("", 9, MUTED)
    pdf.cell(CONTENT_W, 12,
             f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} UTC")
    pdf.ln(20)

    # -- Section helpers --------------------------------------------------
    def heading(idx: int, text: str):
        ensure_space(34)
        set_font("B", 14, NAVY)
        pdf.cell(CONTENT_W, 18, _safe(f"{idx}. {text}"))
        pdf.ln(20)
        pdf.set_draw_color(*ACCENT)
        pdf.set_line_width(1.6)
        pdf.line(MARGIN, pdf.get_y(), MARGIN + 56, pdf.get_y())
        pdf.set_line_width(0.2)
        pdf.ln(10)

    def cards(items: list[tuple[str, Any]], value_color: tuple | None = None):
        ensure_space(64)
        n = len(items)
        if not n:
            return
        gap = 10
        w = (CONTENT_W - gap * (n - 1)) / n
        h = 54
        start_y = pdf.get_y()
        for i, (label, value) in enumerate(items):
            x = MARGIN + i * (w + gap)
            pdf.set_fill_color(*CARD_BG)
            pdf.set_draw_color(*GRID)
            pdf.rect(x, start_y, w, h, "DF")
            pdf.set_xy(x + 8, start_y + 8)
            set_font("B", 16, value_color or NAVY)
            pdf.cell(w - 16, 20, _safe(value), align="C")
            pdf.set_xy(x + 8, start_y + 32)
            set_font("", 8, MUTED)
            pdf.cell(w - 16, 10, _safe(str(label).upper()), align="C")
        pdf.set_y(start_y + h + 12)

    def paragraph(lines: list[str], size: float = 10):
        set_font("", size)
        for line in lines:
            for piece in _wrap(pdf, line, CONTENT_W):
                ensure_space(14)
                pdf.cell(CONTENT_W, 14, piece)
                pdf.ln(14)
        pdf.ln(4)

    def bullets(items: list[tuple[str, tuple]], size: float = 10):
        for text, color in items:
            pieces = _wrap(pdf, text, CONTENT_W - 18)
            ensure_space(14 * len(pieces) + 2)
            start_y = pdf.get_y()
            set_font("B", size, color)
            pdf.set_xy(MARGIN, start_y)
            pdf.cell(12, 14, "\u2022")
            set_font("", size)
            for j, piece in enumerate(pieces):
                pdf.set_xy(MARGIN + 14, start_y + j * 14)
                pdf.cell(CONTENT_W - 14, 14, piece)
            pdf.set_y(start_y + 14 * len(pieces))

    def bars(items: list[tuple[str, float, float]], fmt=None):
        # Horizontal proportional bars with a value label at the right.
        label_w, value_w = 150, 90
        bar_x = MARGIN + label_w
        bar_max_w = CONTENT_W - label_w - value_w
        for label, value, maximum in items:
            ensure_space(20)
            y = pdf.get_y()
            set_font("", 9)
            pdf.set_xy(MARGIN, y)
            pdf.cell(label_w, 14, _safe(label))
            pdf.set_fill_color(*LIGHT_BG)
            pdf.rect(bar_x, y + 2, bar_max_w, 10, "F")
            ratio = (value / maximum) if maximum else 0
            ratio = max(0.0, min(1.0, ratio))
            pdf.set_fill_color(*ACCENT)
            pdf.rect(bar_x, y + 2, bar_max_w * ratio, 10, "F")
            set_font("B", 9, NAVY)
            pdf.set_xy(bar_x + bar_max_w + 6, y)
            pdf.cell(value_w, 14, _safe(fmt(value) if fmt else value))
            pdf.set_y(y + 18)

    def callout(lines: list[str]):
        set_font("I", 9, MUTED)
        wrapped: list[str] = []
        for line in lines:
            wrapped.extend(_wrap(pdf, line, CONTENT_W - 20))
        height = 12 + 13 * len(wrapped) + 8
        ensure_space(height)
        y = pdf.get_y()
        pdf.set_fill_color(*CARD_BG)
        pdf.set_draw_color(*GRID)
        pdf.rect(MARGIN, y, CONTENT_W, height, "DF")
        for j, piece in enumerate(wrapped):
            pdf.set_xy(MARGIN + 10, y + 8 + j * 13)
            pdf.cell(CONTENT_W - 20, 13, piece)
        pdf.set_y(y + height + 10)

    def table(headers, rows, widths, aligns):
        def draw_header():
            y = pdf.get_y()
            pdf.set_fill_color(*NAVY)
            pdf.rect(MARGIN, y, CONTENT_W, 20, "F")
            x = MARGIN
            set_font("B", 9, (255, 255, 255))
            for header, w, align in zip(headers, widths, aligns):
                pdf.set_xy(x + 5, y + 3)
                pdf.cell(w - 10, 14, _safe(header), align=align)
                x += w
            pdf.set_y(y + 20)

        draw_header()
        for ri, row in enumerate(rows):
            wrapped = [_wrap(pdf, str(c), w - 10) for c, w in zip(row, widths)]
            row_h = max(13 * len(lines) for lines in wrapped)
            if pdf.get_y() + row_h > PAGE_H - 50:
                pdf.add_page()
                draw_header()
            y = pdf.get_y()
            if ri % 2 == 1:
                pdf.set_fill_color(*LIGHT_BG)
                pdf.rect(MARGIN, y, CONTENT_W, row_h, "F")
            x = MARGIN
            set_font("", 9)
            for lines, w, align in zip(wrapped, widths, aligns):
                for j, piece in enumerate(lines):
                    pdf.set_xy(x + 5, y + 2 + j * 13)
                    pdf.cell(w - 10, 13, piece, align=align)
                x += w
            pdf.set_draw_color(*GRID)
            x = MARGIN
            for w in widths:
                pdf.rect(x, y, w, row_h, "D")
                x += w
            pdf.set_y(y + row_h)

    # -- Render sections --------------------------------------------------
    for idx, section in enumerate(sections, start=1):
        heading(idx, section.get("heading", ""))
        if section.get("cards"):
            cards(section["cards"], value_color=section.get("card_value_color"))
        if section.get("lines"):
            paragraph(section["lines"])
        if section.get("bullets"):
            bullets(section["bullets"])
        if section.get("bars"):
            bars(section["bars"], fmt=section.get("bar_fmt"))
        if section.get("table"):
            t = section["table"]
            table(t["headers"], t["rows"], t["col_widths"], t["aligns"])
        if section.get("callout"):
            callout(section["callout"])
        pdf.ln(6)

    # fontTools subsetting of Microsoft fonts logs harmless "MERG NOT
    # subset" warnings; keep the CLI output clean during rendering.
    import logging

    subset_logger = logging.getLogger("fontTools.subset")
    old_level = subset_logger.level
    subset_logger.setLevel(logging.CRITICAL)
    try:
        return pdf.output()
    finally:
        subset_logger.setLevel(old_level)


def _table(headers: list[str], rows: list[list[Any]],
           widths: list[float] | None = None,
           aligns: list[str] | None = None) -> dict:
    """Build a table section; widths default to header-length proportions."""
    if widths is None:
        weights = [max(len(str(h)), 6) for h in headers]
        total = sum(weights) or 1
        widths = [CONTENT_W * w / total for w in weights]
    if aligns is None:
        aligns = ["L"] * len(headers)
    return {"headers": headers, "rows": rows, "col_widths": widths, "aligns": aligns}


# --------------------------------------------------------------------------
# Per-kind section builders (each takes the fetched data dict)
# --------------------------------------------------------------------------

def _commits_sections(data: dict) -> list[dict]:
    commits = data.get("commits", []) or []
    rows = [[c.get("sha"), c.get("date"), c.get("author"), c.get("message")]
            for c in commits]
    summary = (f"Total commits in this download: {len(commits)}"
               + (" (truncated at the download cap)" if data.get("truncated") else ""))
    if not rows:
        summary += " No commits found for this repository."
    return [{
        "heading": "Commits",
        "cards": [("Commits shown", len(commits)),
                  ("Truncated", "Yes" if data.get("truncated") else "No")],
        "lines": [summary],
        "table": _table(["SHA", "Date", "Author", "Message"], rows,
                        widths=[62, 82, 100, 271], aligns=["L", "C", "L", "L"]),
    }]


def _issues_sections(data: dict) -> list[dict]:
    issues = data.get("issues", []) or []
    rows = [[f"#{i.get('number')}", i.get("title"), i.get("state"),
             ", ".join(i.get("labels", []) or []), i.get("updated_at")]
            for i in issues]
    lines = [f"Total issues in this download: {len(issues)}"
             + (" (truncated at the download cap)" if data.get("truncated") else "")]
    if data.get("category_counts"):
        lines.append("Category counts: " + ", ".join(
            f"{k}={v}" for k, v in sorted(data["category_counts"].items())))
    return [{
        "heading": "Issues",
        "cards": [("Issues shown", len(issues)),
                  ("Categories", len(data.get("category_counts") or {}))],
        "lines": lines,
        "table": _table(["#", "Title", "State", "Labels", "Updated"], rows,
                        widths=[34, 211, 52, 110, 108], aligns=["R", "L", "C", "L", "C"]),
    }]


def _prs_sections(data: dict) -> list[dict]:
    prs = data.get("pull_requests", []) or []
    rows = [[f"#{p.get('number')}", p.get("title"), p.get("state"),
             p.get("author"), p.get("updated_at")] for p in prs]
    lines = [f"Total pull requests in this download: {len(prs)}"
             + (" (truncated at the download cap)" if data.get("truncated") else "")]
    return [{
        "heading": "Pull requests",
        "cards": [("Pull requests shown", len(prs))],
        "lines": lines,
        "table": _table(["#", "Title", "State", "Author", "Updated"], rows,
                        widths=[34, 203, 52, 100, 126], aligns=["R", "L", "C", "L", "C"]),
    }]


def _contributors_sections(data: dict) -> list[dict]:
    contributors = data.get("contributors", []) or []
    rows = [[c.get("login"), c.get("contributions")] for c in contributors]
    return [{
        "heading": "Contributors",
        "cards": [("Contributors shown", len(contributors))],
        "lines": [f"Total contributors in this download: {len(contributors)}"],
        "table": _table(["Login", "Contributions"], rows,
                        widths=[325, 190], aligns=["L", "R"]),
    }]


def _overview_sections(data: dict) -> list[dict]:
    repo = data.get("repo", {}) or {}
    lines = [
        f"Description: {repo.get('description') or 'n/a'}",
        f"Stars: {repo.get('stars')} | Forks: {repo.get('forks')} | "
        f"Open issues: {repo.get('open_issues')}",
        f"Primary language: {repo.get('language')} | License: {repo.get('license')} | "
        f"Archived: {repo.get('archived')}",
        f"Default branch: {repo.get('default_branch')} | Topics: "
        f"{', '.join(repo.get('topics') or []) or 'none'}",
        f"Created: {repo.get('created_at')} | Last push: {repo.get('pushed_at')}",
    ]
    languages = data.get("languages", {}) or {}
    lang_rows = sorted(languages.items(), key=lambda kv: -kv[1])
    total_bytes = sum(v for _, v in lang_rows) or 1
    bars = [(name, value, total_bytes) for name, value in lang_rows[:8]]
    return [
        {"heading": "Repository",
         "cards": [("Stars", repo.get("stars")),
                   ("Forks", repo.get("forks")),
                   ("Open issues", repo.get("open_issues")),
                   ("Language", repo.get("language") or "n/a")],
         "lines": lines},
        {"heading": "Languages (bytes by share)",
         "bars": bars,
         "bar_fmt": lambda v: f"{v / total_bytes:.1%}"},
    ]


def _health_sections(data: dict) -> list[dict]:
    repo = data.get("repo", {}) or {}
    health = data.get("health", {}) or {}
    metrics = data.get("metrics", {}) or {}
    sub = health.get("subscores", {}) or {}
    total = health.get("total")
    rating = health.get("rating") or "n/a"
    labels = {"activity": "Activity", "issue_management": "Issue management",
              "pr_flow": "PR flow", "community": "Community & basics"}
    score_bars = [(label, sub.get(k, {}).get("score", 0), sub.get(k, {}).get("max", 1))
                  for k, label in labels.items()]
    metric_rows = [[k.replace("_", " "), v] for k, v in sorted(metrics.items())]
    return [
        {"heading": "Health score",
         "cards": [("Health score", f"{total}/100" if total is not None else "n/a"),
                   ("Rating", rating),
                   ("Window (days)", data.get("window_days", metrics.get("window_days", "n/a")))],
         "card_value_color": RATING_COLORS.get(rating, NAVY)},
        {"heading": "Subscores",
         "bars": score_bars,
         "bar_fmt": lambda v: f"{int(v) if float(v).is_integer() else v}"},
        {"heading": "Strengths",
         "bullets": [(s, GREEN) for s in (health.get("strengths", []) or ["None identified."])]},
        {"heading": "Concerns",
         "bullets": [(c, AMBER) for c in (health.get("concerns", []) or ["None identified."])]},
        {"heading": "Repository",
         "lines": [f"{repo.get('full_name')}: {repo.get('description') or ''}",
                   f"Stars: {repo.get('stars')} | Forks: {repo.get('forks')} | "
                   f"Open issues: {repo.get('open_issues')}"]},
        {"heading": "Key metrics", "lines": [],
         "table": _table(["Metric", "Value"], metric_rows,
                         widths=[330, 185], aligns=["L", "R"])},
    ]


SECTION_BUILDERS = {
    "commits": _commits_sections,
    "issues": _issues_sections,
    "pull_requests": _prs_sections,
    "contributors": _contributors_sections,
    "overview": _overview_sections,
    "health": _health_sections,
}

# Human-readable titles per kind.
TITLES = {
    "commits": "Commit History",
    "issues": "Issues",
    "pull_requests": "Pull Requests",
    "contributors": "Contributors",
    "overview": "Repository Overview",
    "health": "Repository Health Report",
}

# Short subtitle shown under the cover title (kept factual, from the data).
_SUBTITLES = {
    "commits": "Paginated commit history",
    "issues": "Issue list with heuristic categories",
    "pull_requests": "Pull request list",
    "contributors": "Top contributors by contribution count",
    "overview": "Repository profile and language breakdown",
    "health": "Deterministic activity and health metrics",
}


def _repo_slug(full_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", str(full_name).replace("/", "-")).strip("-")


def _downloads_dir() -> Path:
    """User's Downloads folder; falls back to reports/ if unwritable."""
    try:
        DOWNLOADS_DIR.mkdir(parents=True, exist_ok=True)
        if DOWNLOADS_DIR.is_dir():
            return DOWNLOADS_DIR
    except OSError:
        pass
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    return REPORTS_DIR


def save_pdf(kind: str, data: dict, downloads_dir: Path | None = None) -> dict:
    """Render ``data`` of the given ``kind`` and save a PDF to ~/Downloads.

    Returns ``{"pdf_path", "kind", "row_count", "truncated"}``. Raises
    ``ValueError`` for an unknown kind. The caller (tool layer) converts
    errors to a user-visible message.
    """
    if kind not in SECTION_BUILDERS:
        raise ValueError(
            f"Unknown PDF kind {kind!r}. Valid kinds: {', '.join(sorted(SECTION_BUILDERS))}"
        )
    repo = (data.get("repo") or {}).get("full_name") or data.get("repo_full_name") or "unknown"
    if isinstance(repo, dict):
        repo = repo.get("full_name") or "unknown"
    truncated = bool(data.get("truncated"))
    row_count = int(data.get("row_count") or 0)
    sections = SECTION_BUILDERS[kind](data)
    if data.get("caveats"):
        sections.append({"heading": "Sample sizes & caveats",
                         "callout": [str(c) for c in data["caveats"]]})
    title = f"{TITLES[kind]}: {repo}"
    meta = _SUBTITLES.get(kind, "")
    if row_count:
        meta += f"  |  Rows: {row_count}" + ("  (truncated at cap)" if truncated else "")
    pdf_bytes = _build_pdf(title, meta.strip(), sections)

    directory = Path(downloads_dir) if downloads_dir is not None else _downloads_dir()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    pdf_path = directory / f"{_repo_slug(repo)}-{kind}-{stamp}.pdf"
    pdf_path.write_bytes(pdf_bytes)
    return {"pdf_path": str(pdf_path), "kind": kind,
            "row_count": row_count, "truncated": truncated}


def clamp_limit(limit: int | None, default: int = 100) -> int:
    """Clamp a user-requested download limit to [1, MAX_PDF_ROWS]."""
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        return default
    return max(1, min(limit, MAX_PDF_ROWS))
