"""High-level local file ingestion routed through Runtime content processing."""
from __future__ import annotations

import base64
import hashlib
import mimetypes
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


RUNTIME_FILE_LIMIT = 20 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class FileResult:
    source: str
    filename: str
    mime_type: str
    detected_kind: str
    text: str
    source_sha256: str
    source_size_bytes: int
    supported: bool
    partial: bool
    warnings: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)
    request_id: str | None = None


def _content_type(path: Path, mime_type: str) -> str:
    suffix = path.suffix.casefold()
    if suffix in {".md", ".markdown"}:
        return "markdown"
    if suffix == ".json" or mime_type == "application/json":
        return "json"
    if suffix in {".py", ".js", ".ts", ".rs", ".go", ".c", ".cpp", ".h", ".sh", ".toml", ".yaml", ".yml"}:
        return "code"
    if suffix == ".csv":
        return "csv"
    if suffix == ".tsv":
        return "tsv"
    return "text"


class FileResource:
    """Read local files with filename/MIME hints and Runtime-authoritative parsing."""

    def __init__(self, client: Any, *, max_bytes: int = RUNTIME_FILE_LIMIT):
        if not 1 <= max_bytes <= RUNTIME_FILE_LIMIT:
            raise ValueError(f"max_bytes must be between 1 and {RUNTIME_FILE_LIMIT}")
        self.client = client
        self.max_bytes = max_bytes

    def read(self, path: str | Path, *, profile: str = "agent",
             compression_level: int = 0, query: str | None = None) -> FileResult:
        source = Path(path).expanduser()
        if not source.is_file():
            raise FileNotFoundError(source)
        size = source.stat().st_size
        if size > self.max_bytes:
            raise ValueError(f"file is {size} bytes; configured limit is {self.max_bytes} bytes")
        data = source.read_bytes()
        mime_type = mimetypes.guess_type(source.name)[0] or "application/octet-stream"
        content_type = _content_type(source, mime_type)
        common: dict[str, Any] = {
            "filename": source.name, "mime_type": mime_type,
            "profile": profile, "compression_level": compression_level,
        }
        binary_suffixes = {
            ".pdf", ".docx", ".pptx", ".xlsx", ".xlsm", ".odt", ".ods",
            ".odp", ".zip", ".png", ".jpg", ".jpeg", ".gif", ".webp",
            ".bmp", ".tif", ".tiff", ".mp3", ".wav", ".flac", ".ogg",
            ".m4a", ".aac", ".mp4", ".mov", ".mkv", ".webm", ".avi",
        }
        binary_mime_types = {
            "application/pdf", "application/zip",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "application/vnd.openxmlformats-officedocument.presentationml.presentation",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        }
        is_binary = (
            source.suffix.casefold() in binary_suffixes
            or mime_type in binary_mime_types
            or mime_type.startswith(("image/", "audio/", "video/"))
            or b"\\x00" in data
        )
        try:
            text = data.decode("utf-8-sig") if not is_binary else None
        except UnicodeDecodeError:
            text = None
        if text is not None:
            common.update({"content": text, "content_type": content_type})
        else:
            common["file_base64"] = base64.b64encode(data).decode("ascii")
        if query is not None:
            common["query"] = query
        request_id = uuid.uuid4().hex
        raw = self.client.request("POST", "content/process", json_body=common,
                                  headers={"X-ARC-Request-ID": request_id})
        digest = hashlib.sha256(data).hexdigest()
        result_digest = str(raw.get("source_sha256") or digest)
        if result_digest != digest:
            raise ValueError("Runtime source digest does not match the supplied file")
        return FileResult(
            source=str(source.resolve()), filename=source.name, mime_type=mime_type,
            detected_kind=str(raw.get("detected_type") or raw.get("content_type") or content_type),
            text=str(raw.get("content") or ""), source_sha256=digest, source_size_bytes=size,
            supported=bool(raw.get("supported", True)), partial=bool(raw.get("partial", False)),
            warnings=tuple(str(item) for item in raw.get("warnings", [])),
            metadata=dict(raw.get("modality_metadata") or {}), raw=dict(raw),
            request_id=request_id,
        )

    process = read


class AsyncFileResource(FileResource):
    async def read(self, path: str | Path, *, profile: str = "agent",
                   compression_level: int = 0, query: str | None = None) -> FileResult:
        # File IO is bounded by the configured Runtime limit; do it off the event loop.
        import asyncio
        source = Path(path).expanduser()
        if not source.is_file():
            raise FileNotFoundError(source)
        size = source.stat().st_size
        if size > self.max_bytes:
            raise ValueError(f"file is {size} bytes; configured limit is {self.max_bytes} bytes")
        data = await asyncio.to_thread(source.read_bytes)
        mime_type = mimetypes.guess_type(source.name)[0] or "application/octet-stream"
        content_type = _content_type(source, mime_type)
        common: dict[str, Any] = {
            "filename": source.name, "mime_type": mime_type,
            "profile": profile, "compression_level": compression_level,
        }
        binary_suffixes = {
            ".pdf", ".docx", ".pptx", ".xlsx", ".xlsm", ".odt", ".ods",
            ".odp", ".zip", ".png", ".jpg", ".jpeg", ".gif", ".webp",
            ".bmp", ".tif", ".tiff", ".mp3", ".wav", ".flac", ".ogg",
            ".m4a", ".aac", ".mp4", ".mov", ".mkv", ".webm", ".avi",
        }
        binary_mime_types = {
            "application/pdf", "application/zip",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "application/vnd.openxmlformats-officedocument.presentationml.presentation",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        }
        is_binary = (
            source.suffix.casefold() in binary_suffixes
            or mime_type in binary_mime_types
            or mime_type.startswith(("image/", "audio/", "video/"))
            or b"\\x00" in data
        )
        try:
            decoded = data.decode("utf-8-sig") if not is_binary else None
        except UnicodeDecodeError:
            decoded = None
        if decoded is not None:
            common.update({"content": decoded, "content_type": content_type})
        else:
            common["file_base64"] = base64.b64encode(data).decode("ascii")
        if query is not None:
            common["query"] = query
        request_id = uuid.uuid4().hex
        raw = await self.client.request("POST", "content/process", json_body=common,
                                        headers={"X-ARC-Request-ID": request_id})
        digest = hashlib.sha256(data).hexdigest()
        result_digest = str(raw.get("source_sha256") or digest)
        if result_digest != digest:
            raise ValueError("Runtime source digest does not match the supplied file")
        return FileResult(
            source=str(source.resolve()), filename=source.name, mime_type=mime_type,
            detected_kind=str(raw.get("detected_type") or raw.get("content_type") or content_type),
            text=str(raw.get("content") or ""), source_sha256=digest, source_size_bytes=size,
            supported=bool(raw.get("supported", True)), partial=bool(raw.get("partial", False)),
            warnings=tuple(str(item) for item in raw.get("warnings", [])),
            metadata=dict(raw.get("modality_metadata") or {}), raw=dict(raw),
            request_id=request_id,
        )

    process = read
