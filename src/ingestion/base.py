"""Abstract source-adapter interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Any

from src.ingestion.schemas import RawDocument


class SourceAdapter(ABC):
    """Each data source implements this. Stateless — no caching inside the adapter."""

    @abstractmethod
    def fetch(self, config: dict[str, Any]) -> None:
        """Download raw artifacts to disk. Idempotent by default."""

    @abstractmethod
    def parse(self) -> Iterator[RawDocument]:
        """Yield normalized RawDocuments from the on-disk raw artifacts."""

    @property
    @abstractmethod
    def source_name(self) -> str:
        """Stable short name, e.g. 'nber' or 'bis'."""
