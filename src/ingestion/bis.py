"""BIS Central Bankers' Speeches source adapter.

BIS publishes per-year zip files at
`https://www.bis.org/speeches/speeches_<year>.zip`, each containing a single
CSV with columns: url, title, description, date, text, author.

We restrict to the institution allowlist (§2.2) using a hand-curated lookup
table at `config/institutions.yaml`. Resolution order per speech:
  1. Exact (case-insensitive) match on `speaker` against the institution's
     speakers list.
  2. Substring match on title/description against the institution's
     title_patterns list.
  3. Otherwise institution_normalized = None and the speech is dropped (when
     `drop_unresolved_institutions` is true).
"""

from __future__ import annotations

import io
import logging
import re
import zipfile
from collections.abc import Iterator
from datetime import date, datetime
from pathlib import Path
from typing import Any

import httpx
import polars as pl

from src.ingestion.base import SourceAdapter
from src.ingestion.schemas import RawDocument
from src.utils.config import DATA_DIR, load_institutions, load_pipeline_config
from src.utils.text import clean_text, doc_hash

log = logging.getLogger(__name__)

_NON_ALPHA = re.compile(r"[^a-z]+")


def _normalize_speaker_key(name: str) -> str:
    """Lowercase + strip non-alpha + collapse whitespace for speaker lookup."""
    return _NON_ALPHA.sub(" ", name.lower()).strip()


class InstitutionResolver:
    """Builds an in-memory lookup index from `institutions.yaml`."""

    def __init__(self, institutions_cfg: dict[str, Any] | None = None) -> None:
        self._cfg = (institutions_cfg or load_institutions())["institutions"]
        # speaker_key -> institution_key
        self._speaker_index: dict[str, str] = {}
        # list of (lowercased_pattern, institution_key)
        self._pattern_index: list[tuple[str, str]] = []
        for inst_key, inst in self._cfg.items():
            for sp in inst.get("speakers", []) or []:
                self._speaker_index[_normalize_speaker_key(sp)] = inst_key
            for pat in inst.get("title_patterns", []) or []:
                self._pattern_index.append((pat.lower(), inst_key))

    def resolve(self, speaker: str | None, title: str | None, description: str | None) -> str | None:
        if speaker:
            key = _normalize_speaker_key(speaker)
            if key in self._speaker_index:
                return self._speaker_index[key]
            # Try matching just the leading "First Last" portion (BIS sometimes
            # appends honorifics or extra tokens).
            tokens = key.split()
            for n in range(len(tokens), 1, -1):
                sub = " ".join(tokens[:n])
                if sub in self._speaker_index:
                    return self._speaker_index[sub]
        haystack = " ".join(filter(None, [title, description])).lower()
        for pat, inst_key in self._pattern_index:
            if pat in haystack:
                return inst_key
        return None


class BISAdapter(SourceAdapter):
    @property
    def source_name(self) -> str:
        return "bis"

    def _raw_dir(self) -> Path:
        d = DATA_DIR / "raw" / "bis"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def fetch(self, config: dict[str, Any] | None = None) -> None:
        cfg = (config or load_pipeline_config())["sources"]["bis"]
        years = cfg.get("years", [])
        url_tmpl = cfg["yearly_url_template"]
        out_dir = self._raw_dir()
        with httpx.Client(timeout=120.0, follow_redirects=True) as client:
            for year in years:
                url = url_tmpl.format(year=year)
                target = out_dir / f"speeches_{year}.zip"
                log.info("BIS fetch: %s -> %s", url, target)
                r = client.get(url)
                r.raise_for_status()
                target.write_bytes(r.content)

    def _read_year(self, year: int) -> pl.DataFrame:
        path = self._raw_dir() / f"speeches_{year}.zip"
        with zipfile.ZipFile(path) as z:
            inner = f"speeches_{year}.csv"
            data = z.read(inner)
        return pl.read_csv(io.BytesIO(data))

    def parse(self) -> Iterator[RawDocument]:
        cfg_full = load_pipeline_config()
        cfg = cfg_full["sources"]["bis"]
        years = cfg.get("years", [])
        allow = set(cfg["institution_allowlist"])
        drop_unresolved = bool(cfg.get("drop_unresolved_institutions", True))
        date_range = cfg_full["filters"]["date_range"]
        start_date = (
            datetime.fromisoformat(date_range["start"]).date()
            if date_range.get("start")
            else date.min
        )
        end_date = (
            datetime.fromisoformat(date_range["end"]).date()
            if date_range.get("end")
            else date.max
        )
        min_text_len = int(cfg_full["filters"]["min_text_length"])
        prep_cfg = cfg_full["preprocessing"]

        resolver = InstitutionResolver()
        institutions_meta = load_institutions()["institutions"]

        for year in years:
            df = self._read_year(year)
            for row in df.iter_rows(named=True):
                date_str = (row.get("date") or "").strip()
                if not date_str:
                    continue
                try:
                    d_obj = datetime.fromisoformat(date_str.split(" ")[0]).date()
                except ValueError:
                    continue
                if d_obj < start_date or d_obj > end_date:
                    continue

                raw_text = (row.get("text") or "").strip()
                if not raw_text:
                    continue

                title = (row.get("title") or "").strip()
                description = (row.get("description") or "").strip()
                speaker = (row.get("author") or "").strip() or None

                inst_key = resolver.resolve(speaker, title, description)
                if inst_key is None and drop_unresolved:
                    continue
                if inst_key is not None and inst_key not in allow:
                    continue

                cleaned = clean_text(
                    raw_text,
                    strip_footnotes=prep_cfg.get("strip_footnote_markers", True),
                    normalize_ws=prep_cfg.get("normalize_whitespace", True),
                )
                if len(cleaned) < min_text_len:
                    continue

                # doc_id from URL slug; falls back to date+speaker if no URL.
                url = (row.get("url") or "").strip() or None
                slug: str
                if url:
                    slug = url.rstrip("/").split("/")[-1].replace(".htm", "")
                else:
                    slug = f"{d_obj.isoformat()}_{(speaker or 'unknown').replace(' ', '_')}"

                inst_display = (
                    institutions_meta.get(inst_key, {}).get("display_name") if inst_key else None
                )
                authors = [speaker] if speaker else []

                yield RawDocument(
                    doc_id=f"bis_{slug}",
                    doc_hash=doc_hash(cleaned),
                    source="bis",
                    title=title,
                    authors=authors,
                    institution_raw=speaker,  # we keep speaker string as the "raw" source
                    institution_normalized=inst_display,
                    date=d_obj,
                    raw_text=raw_text,
                    cleaned_text=cleaned,
                    jel_codes=None,
                    url=url,
                )
