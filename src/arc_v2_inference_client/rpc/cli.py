"""Command-line entry point for the ARC Inference Client RPC worker."""
from __future__ import annotations

import argparse
import asyncio
import os
import sys


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="arc-inference-rpc",
        description="Start the ARC Inference Client JSON-RPC worker on stdin/stdout.",
    )
    parser.add_argument("--runtime-url", help="Override ARC_RUNTIME_URL for this worker")
    parser.add_argument("--memory-url", help="Override ARC_MEMORY_URL for this worker")
    parser.add_argument("--session-db", help="Override ARC_SESSION_DB_PATH for this worker")
    parser.add_argument("--version", action="store_true", help="Print SDK and RPC protocol versions")
    args = parser.parse_args()

    if args.version:
        from .protocol import PROTOCOL_VERSION
        try:
            from importlib.metadata import version
            sdk_version = version("arc-v2-inference-client")
        except Exception:
            from arc_v2_inference_client import __version__
            sdk_version = str(__version__)
        print(f"ARC Inference Client {sdk_version} (RPC {PROTOCOL_VERSION})")
        return

    if args.runtime_url:
        os.environ["ARC_RUNTIME_URL"] = args.runtime_url
    if args.memory_url:
        os.environ["ARC_MEMORY_URL"] = args.memory_url
    if args.session_db:
        os.environ["ARC_SESSION_DB_PATH"] = args.session_db

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        return
    except Exception as exc:
        print(f"arc-inference-rpc: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


async def _run() -> None:
    from .server import serve_stdio
    await serve_stdio()


if __name__ == "__main__":
    main()
