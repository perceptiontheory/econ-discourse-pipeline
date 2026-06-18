"""NBER source adapter.

NBER publishes column-normalized TSVs under
`https://data.nber.org/nber_paper_chapter_metadata/tsv/`. Each file has a `paper`
key and one extra column. We download the abs/title/auths/date/jel files and
join on `paper`, restricting to the `w`-prefixed working-paper series and to
the date range from config.

References §2.1, §4.1.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from datetime import date, datetime
from pathlib import Path
from typing import Any

import httpx
import polars as pl

from src.ingestion.base import SourceAdapter
from src.ingestion.schemas import RawDocument
from src.utils.config import DATA_DIR, load_pipeline_config
from src.utils.text import clean_text, doc_hash

log = logging.getLogger(__name__)


class NBERAdapter(SourceAdapter):
    @property
    def source_name(self) -> str:
        return "nber"

    def _raw_dir(self) -> Path:
        d = DATA_DIR / "raw" / "nber"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def fetch(self, config: dict[str, Any] | None = None) -> None:
        cfg = (config or load_pipeline_config())["sources"]["nber"]
        base = cfg["metadata_url"].rstrip("/") + "/"
        out_dir = self._raw_dir()
        with httpx.Client(timeout=120.0, follow_redirects=True) as client:
            for fname in cfg["files"]:
                url = base + fname
                target = out_dir / fname
                log.info("NBER fetch: %s -> %s", url, target)
                r = client.get(url)
                r.raise_for_status()
                target.write_bytes(r.content)

    def parse(self) -> Iterator[RawDocument]:
        cfg_full = load_pipeline_config()
        cfg = cfg_full["sources"]["nber"]
        url_template = cfg["paper_url_template"]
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

        d = self._raw_dir()

        # Read each TSV with quote_char=None so embedded quotes don't break parsing.
        # NBER abstract text contains literal double-quotes that aren't paired.
        read_kwargs = dict(separator="\t", quote_char=None, infer_schema_length=0)

        df_abs = pl.read_csv(d / "abs.tsv", **read_kwargs)
        df_title = pl.read_csv(d / "title.tsv", **read_kwargs)
        df_date = pl.read_csv(d / "date.tsv", **read_kwargs)
        df_auth = pl.read_csv(d / "auths.tsv", **read_kwargs)
        df_jel = pl.read_csv(d / "jel.tsv", **read_kwargs)

        # Aggregate authors and JEL codes per paper.
        auths = df_auth.group_by("paper").agg(pl.col("name").alias("authors"))
        jels = df_jel.group_by("paper").agg(pl.col("jel").alias("jel_codes"))

        # Inner-join: every paper must have title + abstract + date.
        joined = (
            df_abs.join(df_title, on="paper", how="inner")
            .join(df_date, on="paper", how="inner")
            .join(auths, on="paper", how="left")
            .join(jels, on="paper", how="left")
        )

        # Restrict to active working-paper series ("w" prefix) per §2.1.
        joined = joined.filter(pl.col("paper").str.starts_with("w"))

        # Drop NULL/empty abstracts.
        joined = joined.filter(pl.col("abstract").is_not_null() & (pl.col("abstract") != "NULL"))

        # Parse issue_date and apply date range. NBER uses 0000-00-00 for missing.
        rows = joined.iter_rows(named=True)
        for row in rows:
            paper_id = row["paper"]
            issue = row["issue_date"]
            if not issue or issue.startswith("0000"):
                continue
            try:
                d_obj = datetime.fromisoformat(issue).date()
            except ValueError:
                continue
            if d_obj < start_date or d_obj > end_date:
                continue

            raw_text = (row["abstract"] or "").strip()
            if not raw_text:
                continue

            cleaned = clean_text(
                raw_text,
                strip_footnotes=prep_cfg.get("strip_footnote_markers", True),
                normalize_ws=prep_cfg.get("normalize_whitespace", True),
            )
            if len(cleaned) < min_text_len:
                continue

            authors = [a for a in (row.get("authors") or []) if a]
            jels = sorted({j for j in (row.get("jel_codes") or []) if j})

            yield RawDocument(
                doc_id=f"nber_{paper_id}",
                doc_hash=doc_hash(cleaned),
                source="nber",
                title=(row["title"] or "").strip(),
                authors=authors,
                institution_raw=None,
                institution_normalized=None,
                date=d_obj,
                raw_text=raw_text,
                cleaned_text=cleaned,
                jel_codes=jels or None,
                url=url_template.format(paper_id=paper_id),
            )
