"""Abstract classification-engine interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from src.classification.schemas import ClassifiedDocument
from src.ingestion.schemas import RawDocument


class ClassificationEngine(ABC):
    """Hand-crafted baseline and DSPy compiled program both implement this."""

    @abstractmethod
    def classify(self, doc: RawDocument) -> ClassifiedDocument:
        """Classify one document. Should never raise; failures land in status."""

    @property
    @abstractmethod
    def engine_name(self) -> str:
        """'baseline' | 'dspy'."""

    @property
    @abstractmethod
    def prompt_version(self) -> str:
        """Semver of the prompt or compiled program."""

    @property
    @abstractmethod
    def model(self) -> str:
        """Model id, e.g. 'claude-sonnet-4-6'."""
