from collections.abc import Iterator
import contextlib
import os
import sys
from typing import Literal

from mcp.server.mcpserver import MCPServer

Transport = Literal["stdio", "streamable-http"]


@contextlib.contextmanager
def stdout_to_stderr() -> Iterator[None]:
    sys.stdout.flush()
    saved = os.dup(1)
    os.dup2(2, 1)
    try:
        yield
    finally:
        sys.stdout.flush()
        os.dup2(saved, 1)
        os.close(saved)


def serve(server: MCPServer, transport: Transport, *, host: str = "127.0.0.1", port: int = 8765) -> None:
    if transport == "stdio":
        server.run("stdio")
    else:
        server.run("streamable-http", host=host, port=port)
