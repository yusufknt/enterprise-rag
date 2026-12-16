"""Download the corpus described in config/corpus.yaml.

Idempotent: a file already listed in the manifest with a matching SHA-256 is not fetched again.
Polite: a small worker pool, an identifying User-Agent, and backoff on 429/5xx.
"""

from __future__ import annotations

import fnmatch
import hashlib
import io
import logging
import time
import zipfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Final
from urllib.parse import unquote, urlparse

import httpx

from ragintel.corpus.sources import CorpusConfig, Manifest, ManifestEntry, Source

log = logging.getLogger(__name__)

USER_AGENT: Final = "ragintel-corpus-fetch/0.1 (+research; portfolio RAG benchmark)"
TIMEOUT_S: Final = 60.0
MAX_ATTEMPTS: Final = 4
WORKERS: Final = 4
RETRY_STATUS: Final = frozenset({429, 500, 502, 503, 504})
MANIFEST_NAME: Final = "manifest.json"


class FetchError(Exception):
    pass


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _get(client: httpx.Client, url: str) -> bytes:
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            resp = client.get(url)
        except httpx.TransportError as exc:
            if attempt == MAX_ATTEMPTS:
                raise FetchError(f"{url}: {exc}") from exc
        else:
            if resp.status_code == 200:
                return resp.content
            if resp.status_code not in RETRY_STATUS or attempt == MAX_ATTEMPTS:
                raise FetchError(f"{url}: HTTP {resp.status_code}")
        time.sleep(2.0**attempt)
    raise FetchError(f"{url}: exhausted retries")  # pragma: no cover - loop always returns or raises


def _targets(source: Source) -> Iterator[tuple[str, str]]:
    """(url, relative file name) pairs for sources that are fetched file by file."""
    if source.rfc_range is not None:
        for n in range(source.rfc_range.first, source.rfc_range.last + 1):
            yield f"https://www.rfc-editor.org/rfc/rfc{n}.html", f"rfc{n}.html"
    elif source.url_template is not None:
        for doc_id in source.ids:
            yield source.url_template.format(id=doc_id), f"{doc_id}.{source.format.value}"
    else:
        for url in source.urls:
            yield url, unquote(PurePosixPath(urlparse(url).path).name)


def _matches(name: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatch(name, p) for p in patterns)


def _fetch_zip(client: httpx.Client, source: Source, out_dir: Path) -> list[ManifestEntry]:
    assert source.zip is not None
    data = _get(client, source.zip.url)
    entries: list[ManifestEntry] = []
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for info in zf.infolist():
            # Drop the archive's top-level folder so paths are stable across releases.
            rel = "/".join(PurePosixPath(info.filename).parts[1:])
            if info.is_dir() or not rel or not _matches(rel, source.zip.include):
                continue
            if _matches(rel, source.zip.exclude) or _matches("/" + rel, source.zip.exclude):
                continue
            body = zf.read(info)
            dest = out_dir / source.id / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(body)
            entries.append(
                ManifestEntry(
                    source_id=source.id,
                    path=f"{source.id}/{rel}",
                    url=f"{source.zip.url}#{rel}",
                    sha256=_sha256(body),
                    bytes=len(body),
                )
            )
    return entries


def fetch_corpus(config: CorpusConfig, out_dir: Path, only: set[str] | None = None) -> Manifest:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / MANIFEST_NAME
    manifest = Manifest.load(manifest_path)
    have = {e.path: e for e in manifest.entries if (out_dir / e.path).exists()}

    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT_S, follow_redirects=True) as client:
        for source in config.sources:
            if only and source.id not in only:
                continue
            if source.zip is not None:
                if any(p.startswith(source.id + "/") for p in have):
                    log.info("%s: already extracted", source.id)
                    continue
                log.info("%s: downloading archive", source.id)
                for entry in _fetch_zip(client, source, out_dir):
                    have[entry.path] = entry
                continue

            todo = [(u, n) for u, n in _targets(source) if f"{source.id}/{n}" not in have]
            log.info("%s: %d to fetch", source.id, len(todo))

            def one(item: tuple[str, str], src: Source = source) -> ManifestEntry | tuple[str, str]:
                url, name = item
                try:
                    body = _get(client, url)
                except FetchError as exc:
                    return url, str(exc)
                dest = out_dir / src.id / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(body)
                return ManifestEntry(
                    source_id=src.id, path=f"{src.id}/{name}", url=url, sha256=_sha256(body), bytes=len(body)
                )

            with ThreadPoolExecutor(max_workers=WORKERS) as pool:
                for result in pool.map(one, todo):
                    if isinstance(result, ManifestEntry):
                        have[result.path] = result
                        manifest.failures.pop(result.url, None)
                    else:
                        manifest.failures[result[0]] = result[1]
            manifest.entries = list(have.values())
            manifest.save(manifest_path)

    manifest.entries = list(have.values())
    manifest.save(manifest_path)
    return manifest
