"""Corpus source definitions (config/corpus.yaml) and the download manifest."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class DocFormat(StrEnum):
    HTML = "html"
    PDF = "pdf"
    DOCX = "docx"


class ZipSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    url: str
    include: tuple[str, ...]
    exclude: tuple[str, ...] = ()


class RfcRange(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    first: int
    last: int


class Source(BaseModel):
    """One corpus source. Exactly one of the location fields must be set."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    id: str
    title: str
    format: DocFormat
    license: str
    acl: tuple[str, ...] = Field(min_length=1)
    zip: ZipSpec | None = None
    rfc_range: RfcRange | None = None
    url_template: str | None = None
    ids: tuple[str, ...] = ()
    urls: tuple[str, ...] = ()
    # Where a reader can open the original; zip members are served under this base URL.
    public_base: str | None = None
    # Prepended to the parsed title, with "{stem}" replaced by the file name stem.
    title_prefix: str | None = None

    @model_validator(mode="after")
    def _one_location(self) -> Source:
        kinds = [
            self.zip is not None,
            self.rfc_range is not None,
            self.url_template is not None,
            bool(self.urls),
        ]
        if sum(kinds) != 1:
            raise ValueError(f"source {self.id}: set exactly one of zip, rfc_range, url_template, urls")
        if self.url_template is not None and not self.ids:
            raise ValueError(f"source {self.id}: url_template needs ids")
        return self


class CorpusConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    version: int
    sources: tuple[Source, ...]

    def source(self, source_id: str) -> Source:
        for s in self.sources:
            if s.id == source_id:
                return s
        raise KeyError(source_id)


def load_corpus_config(path: Path) -> CorpusConfig:
    return CorpusConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


class ManifestEntry(BaseModel):
    """A downloaded file. ``path`` is relative to the raw data directory."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    source_id: str
    path: str
    url: str
    sha256: str
    bytes: int


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    entries: list[ManifestEntry] = []
    failures: dict[str, str] = {}

    @classmethod
    def load(cls, path: Path) -> Manifest:
        if not path.exists():
            return cls()
        return cls.model_validate_json(path.read_text(encoding="utf-8"))

    def save(self, path: Path) -> None:
        self.entries.sort(key=lambda e: (e.source_id, e.path))
        path.write_text(self.model_dump_json(indent=1), encoding="utf-8")
