"""Render blog-post.md to a single self-contained HTML file.

Figures referenced as `reports/figures/*.png` are inlined as base64 data URIs so
the output is a single portable file. Run after the analysis notebook has
generated the figures.
"""

from __future__ import annotations

import base64
import mimetypes
import re
from pathlib import Path

from markdown_it import MarkdownIt

REPO = Path(__file__).resolve().parent.parent
MD_PATH = REPO / "blog-post.md"
OUT_PATH = REPO / "blog-post.html"

TITLE = "Does DSPy Beat a Hand-Crafted Prompt?"


def strip_draft_note(md: str) -> str:
    """Drop the leading 'Working draft' blockquote — it's an authoring note,
    not post content, and references placeholders/paths that don't apply to the
    rendered version."""
    lines = md.splitlines()
    out = []
    skipping = False
    for line in lines:
        if line.startswith("> Working draft"):
            skipping = True
            continue
        if skipping:
            if line.startswith(">"):
                continue
            skipping = False
        out.append(line)
    return "\n".join(out)


def inline_images(html: str) -> str:
    """Replace src="..." pointing at local files with base64 data URIs."""

    def repl(match: re.Match) -> str:
        src = match.group(1)
        if src.startswith(("http://", "https://", "data:")):
            return match.group(0)
        path = (REPO / src).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Referenced image not found: {src} -> {path}")
        mime = mimetypes.guess_type(path.name)[0] or "image/png"
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        return f'src="data:{mime};base64,{b64}"'

    return re.sub(r'src="([^"]+)"', repl, html)


CSS = """
:root {
  --fg: #1a1a1a; --muted: #6b6b6b; --bg: #fdfdfc; --accent: #b5402a;
  --border: #e3e3e0; --code-bg: #f4f4f1; --table-stripe: #faf9f6;
}
* { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; }
body {
  margin: 0; background: var(--bg); color: var(--fg);
  font: 18px/1.7 Georgia, 'Iowan Old Style', 'Times New Roman', serif;
}
.wrap { max-width: 760px; margin: 0 auto; padding: 4rem 1.25rem 6rem; }
h1, h2, h3 {
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif;
  line-height: 1.25; color: #111;
}
h1 { font-size: 2.1rem; margin: 0 0 1.5rem; letter-spacing: -0.02em; }
h2 { font-size: 1.5rem; margin: 3rem 0 1rem; padding-top: 1rem; border-top: 1px solid var(--border); letter-spacing: -0.01em; }
h3 { font-size: 1.2rem; margin: 2rem 0 0.75rem; }
p { margin: 0 0 1.15rem; }
a { color: var(--accent); text-decoration: none; border-bottom: 1px solid rgba(181,64,42,0.3); }
a:hover { border-bottom-color: var(--accent); }
strong { color: #000; }
hr { border: none; border-top: 1px solid var(--border); margin: 3rem 0; }
blockquote {
  margin: 1.5rem 0; padding: 0.5rem 1.25rem; border-left: 3px solid var(--accent);
  color: var(--muted); font-style: italic;
}
img { max-width: 100%; height: auto; display: block; margin: 1.5rem auto; }
code {
  font-family: 'SF Mono', Menlo, Consolas, monospace; font-size: 0.85em;
  background: var(--code-bg); padding: 0.15em 0.4em; border-radius: 4px;
}
pre {
  background: var(--code-bg); border: 1px solid var(--border); border-radius: 8px;
  padding: 1rem 1.25rem; overflow-x: auto; line-height: 1.5;
}
pre code { background: none; padding: 0; font-size: 0.82em; }
table {
  border-collapse: collapse; width: 100%; margin: 1.5rem 0; font-size: 0.92rem;
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif;
}
th, td { padding: 0.55rem 0.8rem; text-align: left; border-bottom: 1px solid var(--border); }
th { font-weight: 600; border-bottom: 2px solid #ccc; background: var(--table-stripe); }
tbody tr:nth-child(even) { background: var(--table-stripe); }
td:not(:first-child), th:not(:first-child) { text-align: right; }
.byline { color: var(--muted); font-size: 0.95rem; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; margin: -0.75rem 0 2.5rem; }
@media (max-width: 600px) {
  body { font-size: 16px; }
  .wrap { padding: 2rem 1rem 4rem; }
  h1 { font-size: 1.7rem; }
}
"""


def main() -> None:
    md_text = strip_draft_note(MD_PATH.read_text())
    md = MarkdownIt("gfm-like", {"linkify": False})
    body_html = md.render(md_text)
    body_html = inline_images(body_html)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{TITLE}</title>
<style>{CSS}</style>
</head>
<body>
<article class="wrap">
{body_html}
</article>
</body>
</html>
"""
    OUT_PATH.write_text(html)
    kb = len(html.encode()) / 1024
    print(f"Wrote {OUT_PATH.relative_to(REPO)} ({kb:.0f} KB, fully self-contained)")


if __name__ == "__main__":
    main()
