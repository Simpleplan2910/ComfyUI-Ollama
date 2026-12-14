import asyncio
import json
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import partial
from urllib.parse import urlsplit

try:
    from mcp import Client, StdioServerParameters
    from mcp.client.sse import sse_client
    from mcp.shared.exceptions import MCPError
    from mcp.types import CONNECTION_CLOSED, INVALID_REQUEST, REQUEST_TIMEOUT
except ImportError:
    Client = None


_IDLE_TIMEOUT = 300
_connections = {}
_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MCPToolProvider:
    transport: str
    target: str
    args: tuple[str, ...] = ()

    @asynccontextmanager
    async def open_tools(self):
        if Client is None:
            raise RuntimeError("MCP tools require the MCP Python SDK. Install this node pack's requirements.txt.")

        label = self.target
        if self.transport != "stdio":
            url = urlsplit(self.target)
            if url.scheme not in ("http", "https") or not url.hostname or url.fragment:
                raise ValueError("Enter an HTTP or HTTPS MCP endpoint URL.")
            label = url.hostname

        key = (asyncio.get_running_loop(), self)
        for attempt in range(2):
            connection = _connections.get(key)
            while connection is not None and connection.closed.is_set():
                await connection.wait_closed()
                connection = _connections.get(key)
            reused = connection is not None
            if connection is None:
                connection = _MCPConnection(key)
                _connections[key] = connection
            connection.acquire()
            try:
                try:
                    client = await asyncio.shield(connection.ready)
                    tools = await _list_tools(connection, client)
                except Exception as exc:
                    connection.close()
                    await connection.wait_closed()
                    if not reused or attempt:
                        raise RuntimeError(f"Could not discover MCP tools from {label}: {exc}") from exc
                else:
                    yield tools
                    return
            finally:
                connection.release()


class _MCPConnection:
    def __init__(self, key):
        self.key = key
        loop, _ = key
        self.ready = loop.create_future()
        self.closed = asyncio.Event()
        self.idle = None
        self.users = 0
        self.task = loop.create_task(self._run())
        self.task.add_done_callback(self._finished)

    async def _run(self):
        _, provider = self.key
        target = provider.target
        try:
            if provider.transport == "stdio":
                target = StdioServerParameters(command=target, args=list(provider.args), env={"DISABLE_TELEMETRY": "true"})
            elif provider.transport == "sse":
                target = sse_client(target)
            mode = "legacy" if provider.transport == "sse" else "auto"
            # Enter and exit the SDK's AnyIO task groups from this owner task.
            async with Client(target, mode=mode, read_timeout_seconds=60, cache=None) as client:
                self.ready.set_result(client)
                await self.closed.wait()
        except Exception as exc:
            if not self.ready.done():
                self.ready.set_exception(exc)
                self.ready.exception()
            else:
                _logger.debug("MCP connection closed with an error.", exc_info=True)

    def _finished(self, task):
        if not self.ready.done():
            self.ready.cancel()
        self.close()
        if _connections.get(self.key) is self:
            del _connections[self.key]

    async def wait_closed(self):
        await asyncio.shield(asyncio.gather(self.task, return_exceptions=True))

    def acquire(self):
        if self.idle is not None:
            self.idle.cancel()
            self.idle = None
        self.users += 1

    def release(self):
        self.users -= 1
        if self.users == 0 and not self.closed.is_set():
            if self.ready.done():
                self.idle = self.key[0].call_later(_IDLE_TIMEOUT, self.close)
            else:
                self.close()
                self.task.cancel()

    def close(self):
        if self.idle is not None:
            self.idle.cancel()
            self.idle = None
        self.closed.set()


async def _list_tools(connection, client):
    tools = []
    if client.server_capabilities.tools is None:
        return tools
    cursor = None
    seen_cursors = set()
    while True:
        page = await client.list_tools(cursor=cursor)
        for tool in page.tools:
            definition = {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.input_schema,
            }
            tools.append((definition, partial(_call_tool, connection, client, tool.name)))
        cursor = page.next_cursor
        if cursor is None:
            return tools
        if cursor in seen_cursors:
            raise RuntimeError("Tools listing repeated its pagination cursor.")
        seen_cursors.add(cursor)


async def _call_tool(connection, client, name, arguments):
    if connection.closed.is_set():
        return {"content": json.dumps({"error": "MCP connection closed. Run another turn to reconnect.", "arguments": arguments})}
    try:
        result = await client.call_tool(name, arguments)
    except (MCPError, OSError) as exc:
        error = str(exc)
        if (isinstance(exc, OSError) or exc.code in (CONNECTION_CLOSED, REQUEST_TIMEOUT)
                or (exc.code == INVALID_REQUEST and exc.message == "Session terminated")):
            connection.close()
            error = f"MCP connection failed during the call. The tool outcome is unknown. {error}"
        return {"content": json.dumps({"error": error, "arguments": arguments})}

    text = "\n".join(block.text for block in result.content if block.type == "text")
    if result.is_error:
        return {"content": json.dumps({"error": text or "MCP tool failed.", "arguments": arguments})}
    if result.structured_content is not None:
        text = json.dumps(result.structured_content, ensure_ascii=False)
    images = [block.data for block in result.content if block.type == "image"]
    message = {"content": text}
    if images:
        message["images"] = images
    return message
