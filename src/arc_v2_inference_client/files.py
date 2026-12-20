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


def _media_kind(path: Path, data: bytes, mime_type: str) -> str | None:
    suffix = path.suffix.casefold()
    if mime_type.startswith("image/") or suffix in {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif", ".tiff"}:
        return "image"
    if mime_type.startswith("audio/") or suffix in {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".opus"}:
        return "audio"
    if mime_type.startswith("video/") or suffix in {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}:
        return "video"
    if data.startswith((b"\x89PNG", b"\xff\xd8\xff", b"GIF87a", b"GIF89a")):
        return "image"
    if data.startswith((b"ID3", b"fLaC", b"OggS")) or (
        len(data) >= 12 and data.startswith(b"RIFF") and data[8:12] == b"WAVE"
    ):
        return "audio"
    if len(data) >= 12 and data[4:8] == b"ftyp":
        return "video"
    return None


def _multimodal_message(kind: str, mime_type: str, data: bytes, query: str | None) -> list[dict[str, Any]]:
    encoded = base64.b64encode(data).decode("ascii")
    data_url = f"data:{mime_type};base64,{encoded}"
    prompt = query or {
        "image": "Describe this image and extract any visible text.",
        "audio": "Transcribe this audio and summarize its content. Preserve important wording and names.",
        "video": "Summarize this video, describing its important visual events and any spoken content.",
    }[kind]
    parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    if kind == "image":
        parts.append({"type": "image_url", "image_url": {"url": data_url}})
    elif kind == "audio":
        parts.append({"type": "audio_url", "audio_url": {"url": data_url}})
    else:
        parts.append({"type": "video_url", "video_url": {"url": data_url}})
    return parts


def _check_media_capabilities(kind: str, raw: dict[str, Any]) -> None:
    capabilities = dict(raw.get("capabilities") or {})
    native = set(capabilities.get("native_input_modalities") or [])
    supported = set(capabilities.get("input_modalities") or [])
    audio_stt = raw.get("audio_stt") or {}
    moonshine = bool(raw.get("moonshine_configured"))
    if kind == "image" and "image" not in native:
        raise ValueError("The loaded model has no native image capability; use a model with an image projector.")
    if kind == "audio" and not ({"audio", "audio_transcription"} & (native | supported)) and not moonshine:
        raise ValueError("The loaded Runtime has no native audio input or configured audio transcription fallback.")
    if kind == "video" and not ({"video", "image"} & native):
        raise ValueError("Video processing requires native video support or an image-capable model for frame sampling.")


def _unsupported_media_file_result(
    source: Path, data: bytes, mime_type: str, kind: str, warning: str,
    capabilities: dict[str, Any],
) -> FileResult:
    return FileResult(
        source=str(source.resolve()), filename=source.name, mime_type=mime_type,
        detected_kind=kind, text="",
        source_sha256=hashlib.sha256(data).hexdigest(),
        source_size_bytes=len(data), supported=False, partial=True,
        warnings=(warning,),
        metadata={"route": "chat/completions", "modality": kind},
        raw={"capabilities": capabilities},
    )


def _media_file_result(
    source: Path, data: bytes, mime_type: str, kind: str, request_id: str,
    response: Any,
) -> FileResult:
    warning = response.warning
    raw = dict(response.raw)
    return FileResult(
        source=str(source.resolve()), filename=source.name, mime_type=mime_type,
        detected_kind=kind, text=response.text, source_sha256=hashlib.sha256(data).hexdigest(),
        source_size_bytes=len(data), supported=True, partial=bool(warning),
        warnings=(warning,) if warning else (),
        metadata={"route": "chat/completions", "model": response.model, "modality": kind},
        raw=raw, request_id=request_id,
    )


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
        with source.open("rb") as stream:
            data = stream.read(self.max_bytes + 1)
        if len(data) > self.max_bytes:
            raise ValueError(f"file exceeds the configured {self.max_bytes}-byte limit")
        mime_type = mimetypes.guess_type(source.name)[0] or "application/octet-stream"
        media_kind = _media_kind(source, data, mime_type)
        if media_kind is not None:
            capabilities = self.client.runtime.capabilities()
            try:
                _check_media_capabilities(media_kind, capabilities)
            except ValueError as exc:
                return _unsupported_media_file_result(
                    source, data, mime_type, media_kind, str(exc), capabilities
                )
            request_id = uuid.uuid4().hex
            response = self.client.chat.create(
                [{"role": "user", "content": _multimodal_message(media_kind, mime_type, data, query)}],
                stream=False, _arc_request_id=request_id,
            )
            return _media_file_result(source, data, mime_type, media_kind, request_id, response)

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
            or b"\x00" in data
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
        def _read_bounded() -> bytes:
            with source.open("rb") as stream:
                return stream.read(self.max_bytes + 1)
        data = await asyncio.to_thread(_read_bounded)
        if len(data) > self.max_bytes:
            raise ValueError(f"file exceeds the configured {self.max_bytes}-byte limit")
        mime_type = mimetypes.guess_type(source.name)[0] or "application/octet-stream"
        media_kind = _media_kind(source, data, mime_type)
        if media_kind is not None:
            capabilities = await self.client.runtime.capabilities()
            try:
                _check_media_capabilities(media_kind, capabilities)
            except ValueError as exc:
                return _unsupported_media_file_result(
                    source, data, mime_type, media_kind, str(exc), capabilities
                )
            request_id = uuid.uuid4().hex
            response = await self.client.chat.create(
                [{"role": "user", "content": _multimodal_message(media_kind, mime_type, data, query)}],
                stream=False, _arc_request_id=request_id,
            )
            return _media_file_result(source, data, mime_type, media_kind, request_id, response)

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
            or b"\x00" in data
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
