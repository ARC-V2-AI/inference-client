"""Optional JSON-RPC bridge for local TypeScript/Bun applications.

Importing this package does not start a process or create an inference client.
"""
from .protocol import PROTOCOL_NAME, PROTOCOL_VERSION, RpcFault
from .server import RpcServer, serve_stdio

__all__ = ["PROTOCOL_NAME", "PROTOCOL_VERSION", "RpcFault", "RpcServer", "serve_stdio"]
