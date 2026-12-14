import asyncio
import hashlib
import json
import logging
import re
from collections.abc import Callable, Coroutine
from contextlib import AsyncExitStack
from pathlib import Path
from threading import Lock, Thread
from typing import Any, TypeVar
from urllib.parse import urlsplit

import aiohttp
from aiohttp import web

from comfy.model_management import throw_exception_if_processing_interrupted
from comfy.utils import ProgressBar
from comfy_api.latest import io
from comfy_api_nodes.util.conversions import tensor_to_base64_string
from comfy_execution.progress import get_progress_state
from comfy_execution.utils import get_executing_context
from folder_paths import is_within_directory
from server import PromptServer

from .history import SessionHistory
from .mcp_tools import MCPToolProvider
from .models import ChatMessage, _ChatPayload, _ChatResponse


DEFAULT_SERVER_URL = "http://127.0.0.1:11434"
MAX_IMAGE_PIXELS = 1_000_000
_CHAT_START_TIMEOUT = 60
_CHAT_IDLE_TIMEOUT = 5
_CHAT_TOTAL_TIMEOUT = 600
SKILLS_DIRECTORY = Path(__file__).with_name("skills")
OllamaSkillList = io.Custom("OLLAMA_SKILLS")
MCPServerList = io.Custom("OLLAMA_MCP_SERVER")
_logger = logging.getLogger(__name__)
_agent_loop: asyncio.AbstractEventLoop | None = None
_agent_loop_lock = Lock()


class OllamaSkills(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        skill_names = sorted(_skill_files())
        return io.Schema(
            node_id="OllamaSkills",
            display_name="Ollama Skills",
            category="text/ollama",
            description="Load a local skill's SKILL.md and append it to an Ollama Agent skill chain.",
            inputs=[
                OllamaSkillList.Input("skills", optional=True),
                io.Combo.Input("skill", options=skill_names, default=next(iter(skill_names), None), socketless=True),
            ],
            outputs=[OllamaSkillList.Output(display_name="skills")],
        )

    @classmethod
    def fingerprint_inputs(cls, skill, skills=None):
        return hashlib.sha256(_skill_file(skill).read_bytes()).hexdigest()

    @classmethod
    def execute(cls, skill, skills=None) -> io.NodeOutput:
        instructions = _skill_file(skill).read_text(encoding="utf-8")
        return io.NodeOutput([*(skills or ()), instructions])


class OllamaMCPServer(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="OllamaMCPServer",
            display_name="Ollama MCP Server",
            category="text/ollama",
            description="Add an MCP tool provider to an Ollama Agent's server chain.",
            inputs=[
                MCPServerList.Input("mcp_server", optional=True),
                io.DynamicCombo.Input("connection", options=[
                    io.DynamicCombo.Option("stdio", [
                        io.String.Input("command", default="", tooltip="Executable that starts the local MCP server."),
                        io.String.Input("args", default="[]", multiline=True,
                                        tooltip="Command arguments as a JSON array of strings."),
                    ]),
                    io.DynamicCombo.Option("Streamable HTTP", [
                        io.String.Input("url", default="http://127.0.0.1:8000/mcp",
                                        tooltip="URL of an existing MCP endpoint."),
                    ]),
                    io.DynamicCombo.Option("Legacy SSE", [
                        io.String.Input("url", default="http://127.0.0.1:8000/sse",
                                        tooltip="URL of the server's legacy SSE endpoint."),
                    ]),
                ]),
            ],
            outputs=[MCPServerList.Output(display_name="mcp_server")],
        )

    @classmethod
    def execute(cls, connection, mcp_server=None) -> io.NodeOutput:
        if connection["connection"] == "stdio":
            command = connection["command"].strip()
            if not command:
                raise ValueError("Enter the executable for the MCP server.")
            args = json.loads(connection["args"])
            if not isinstance(args, list) or any(not isinstance(arg, str) for arg in args):
                raise ValueError("MCP server arguments must be a JSON array of strings.")
            provider = MCPToolProvider("stdio", command, tuple(args))
        else:
            transport = {"Streamable HTTP": "streamable_http", "Legacy SSE": "sse"}[connection["connection"]]
            provider = MCPToolProvider(transport, connection["url"].strip())
        return io.NodeOutput([*(mcp_server or ()), provider])


class OllamaHistory(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="OllamaHistory",
            display_name="Ollama History",
            category="text/ollama",
            description="Browse a saved Ollama session and choose which turns to include in context.",
        )

    @classmethod
    def execute(cls) -> io.NodeOutput:
        return io.NodeOutput()


class OllamaAgent(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="OllamaAgent",
            display_name="Ollama Agent",
            category="text/ollama",
            description="Generate a reply with Ollama using skills, images, and tools from connected MCP servers.",
            inputs=[
                io.String.Input("model", default="qwen4:35b-a3b"),
                io.String.Input("session", default="", tooltip="Reuse this name to continue a conversation. Leave blank for a one-off run."),
                io.String.Input("prompt", multiline=True, default=""),
                io.String.Input("system_prompt", optional=True, force_input=True,
                                tooltip="Connect text to include before any skill instructions."),
                OllamaSkillList.Input("skills", optional=True),
                MCPServerList.Input("mcp_server", optional=True),
                io.Autogrow.Input("images", optional=True, template=io.Autogrow.TemplateNames(
                    io.Image.Input("image"), names=[f"image{i}" for i in range(1, 101)], min=0,
                )),
                io.Boolean.Input("lock_history", default=False),
                io.Int.Input("max_tool_calls", default=5, min=1),
                io.Combo.Input("thinking", options=["default", "off", "on", "low", "high", "xhigh"], default="default"),
                io.String.Input("server_url", default=DEFAULT_SERVER_URL, advanced=True),
                _sampling_mode_input(optional=True),
            ],
            outputs=[
                io.String.Output(display_name="reply"),
                io.String.Output(display_name="status"),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")

    @classmethod
    def execute(cls, model, prompt, server_url, thinking, skills=None, images=None,
                mcp_server=None, max_tool_calls=5, session="", system_prompt=None,
                sampling_mode: io.DynamicCombo.Type | None = None, **kwargs) -> io.NodeOutput:
        instructions = [system_prompt] if system_prompt else []
        instructions.extend(skills or ())
        messages = []
        if instructions:
            messages.append({"role": "system", "content": "\n\n".join(instructions)})
        messages.append(_user_message(prompt, images))

        payload = _ChatPayload(model=model, messages=messages, stream=False, options=_sampling_options(sampling_mode) or None)
        loop = _get_agent_loop()
        turn = _run_interruptible(_agent_chat, server_url, payload, thinking, mcp_server, max_tool_calls, session)
        return asyncio.run_coroutine_threadsafe(turn, loop).result()


class OllamaGenerateText(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="OllamaGenerateText",
            display_name="Generate Text (Ollama)",
            category="text",
            description="Generate text from a prompt and optional reference images with Ollama.",
            inputs=[
                io.String.Input("model", default="qwen4:35b-a3b", tooltip="Model tag on your Ollama server. Ollama downloads the model if it is missing."),
                io.String.Input("prompt", default="", multiline=True, dynamic_prompts=True),
                io.Int.Input("seed", default=0, min=0, max=2147483647, optional=True,
                             control_after_generate=io.ControlAfterGenerate.randomize),
                io.String.Input("system_prompt", optional=True, force_input=True, tooltip="Connect a Text node with reusable instructions."),
                io.Autogrow.Input("images", optional=True, template=io.Autogrow.TemplateNames(
                    io.Image.Input("image"), names=[f"image{i}" for i in range(1, 51)], min=0,
                ), tooltip="One reference image per socket, sent in socket order. Requires a vision model."),
                io.String.Input("server_url", default=DEFAULT_SERVER_URL, advanced=True),
                io.Int.Input("max_length", default=512, min=1, max=32768, advanced=True, tooltip="Maximum output tokens. Maps to Ollama's num_predict."),
                io.Combo.Input("thinking", options=["off", "default", "on", "low", "high", "xhigh"], default="off", advanced=True,
                               tooltip="Reasoning effort. The named levels available depend on the model."),
                _sampling_mode_input(),
                io.Int.Input("num_ctx", default=8192, min=0, max=1048576, step=256, advanced=True,
                             tooltip="Context window in tokens, including the images. Use 0 for the server default."),
                io.String.Input("keep_alive", default="0", advanced=True,
                                tooltip="How long to retain the model after a request. Use 0 to unload or a duration such as 5m."),
                io.Int.Input("draft_num_predict", default=-1, min=-1, max=16, advanced=True,
                             tooltip="Speculative draft tokens per step. Use -1 for the model default or 0 to disable."),
            ],
            outputs=[
                io.String.Output(display_name="generated_text"),
                io.String.Output(display_name="thinking"),
                io.String.Output(display_name="timing"),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")

    @classmethod
    async def execute(cls, model, prompt, server_url, max_length, thinking, sampling_mode, num_ctx, keep_alive,
                      draft_num_predict, system_prompt=None, images=None, seed=None) -> io.NodeOutput:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append(_user_message(prompt, images))

        options: dict[str, int | float] = {"num_predict": max_length}
        if num_ctx:
            options["num_ctx"] = num_ctx
        if draft_num_predict != -1:
            options["draft_num_predict"] = draft_num_predict
        options.update(_sampling_options(sampling_mode))
        if seed is not None:
            options["seed"] = seed

        payload = _ChatPayload(model=model, messages=messages, options=options)
        keep_alive = keep_alive.strip()
        if keep_alive:
            payload.keep_alive = int(keep_alive) if keep_alive.removeprefix("-").isdecimal() else keep_alive

        response = await _run_interruptible(_chat_response, server_url, payload, thinking)
        reasoning = response.thinking
        if not isinstance(reasoning, str):
            raise RuntimeError("Ollama returned invalid thinking text.")
        return io.NodeOutput(response.content, reasoning, response.timing)


def _sampling_mode_input(optional: bool = False) -> io.DynamicCombo.Input:
    return io.DynamicCombo.Input("sampling_mode", options=[
        io.DynamicCombo.Option("model default", []),
        io.DynamicCombo.Option("custom", [
            io.Float.Input("temperature", default=0.7, min=0.0, max=2.0, step=0.01),
            io.Int.Input("top_k", default=20, min=0, max=1000),
            io.Float.Input("top_p", default=0.8, min=0.0, max=1.0, step=0.01),
            io.Float.Input("min_p", default=0.0, min=0.0, max=1.0, step=0.01),
            io.Float.Input("repeat_penalty", default=1.0, min=0.0, max=5.0, step=0.01),
            io.Float.Input("presence_penalty", default=1.5, min=-2.0, max=2.0, step=0.01),
        ]),
    ], display_name="Sampling Mode", optional=optional, extra_dict={"advanced": True})


def _sampling_options(sampling_mode: io.DynamicCombo.Type | None) -> dict[str, int | float]:
    if sampling_mode and sampling_mode["sampling_mode"] == "custom":
        return {name: value for name, value in sampling_mode.items() if name != "sampling_mode"}
    return {}


def _get_agent_loop() -> asyncio.AbstractEventLoop:
    global _agent_loop
    with _agent_loop_lock:
        if _agent_loop is None:
            # MCP connections belong to this loop and can be reused across turns.
            _agent_loop = asyncio.new_event_loop()
            Thread(target=_agent_loop.run_forever, name="Ollama Agent", daemon=True).start()
        return _agent_loop


def _skill_files():
    return {
        path.parent.name: path
        for path in SKILLS_DIRECTORY.glob("*/SKILL.md")
        if is_within_directory(SKILLS_DIRECTORY, path) and path.is_file()
    }


def _skill_file(skill):
    path = _skill_files().get(skill)
    if path is None:
        raise ValueError(f"Skill {skill!r} was not found in the skills folder.")
    return path


def _user_message(prompt, images):
    message = {"role": "user", "content": prompt}
    if images:
        encoded_images = []
        for name in sorted(images, key=lambda name: int(name.removeprefix("image"))):
            image = images[name]
            if image.shape[0] != 1:
                raise ValueError(f"{name} requires exactly one image, but received {image.shape[0]}. Connect each image to its own socket.")
            height, width = image.shape[1:3]
            total_pixels = MAX_IMAGE_PIXELS if height * width > MAX_IMAGE_PIXELS else None
            encoded_images.append(tensor_to_base64_string(image[0], total_pixels=total_pixels))
        message["images"] = encoded_images
    return message


def _server_url(value):
    value = value.strip().rstrip("/")
    parts = urlsplit(value)
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.query or parts.fragment:
        raise ValueError("Enter an HTTP or HTTPS base URL for the Ollama server.")
    return value


async def _read_json(response):
    try:
        result = await response.json(content_type=None)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    return result if isinstance(result, dict) else None


async def _list_models(session, server_url):
    async with session.get(f"{server_url}/api/tags", allow_redirects=False) as response:
        result = await _read_json(response)
        if response.status != 200:
            error = (result or {}).get("error") or f"HTTP {response.status}"
            raise RuntimeError(f"Ollama could not list local models: {error}")
        models = (result or {}).get("models")
        if not isinstance(models, list) or any(not isinstance(item, dict) for item in models):
            raise RuntimeError("Ollama returned an invalid local model list.")
        return sorted({name for item in models for name in (item.get("model"), item.get("name"))
                       if isinstance(name, str) and name})


@PromptServer.instance.routes.get("/ollama-text-preview/local-models")
async def local_models(request):
    try:
        server_url = _server_url(request.query.get("server_url", DEFAULT_SERVER_URL))
    except ValueError as exc:
        return web.json_response({"error": str(exc)}, status=400)
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as session:
            models = await _list_models(session, server_url)
    except (aiohttp.ClientError, TimeoutError, RuntimeError):
        return web.json_response({"error": "Could not list models. Check the node's server URL and that Ollama is running."}, status=502)
    return web.json_response(models)


@PromptServer.instance.routes.get("/ollama-text-preview/sessions")
async def list_sessions(request):
    names = await asyncio.to_thread(SessionHistory.list_sessions)
    return web.json_response(names, headers={"Cache-Control": "no-store"})


@PromptServer.instance.routes.get("/ollama-text-preview/session-history")
async def session_history(request):
    turns = await asyncio.to_thread(SessionHistory.preview, request.query.get("session", ""))
    return web.json_response(turns, headers={"Cache-Control": "no-store"})


@PromptServer.instance.routes.patch("/ollama-text-preview/session-history")
async def set_session_history_included(request):
    session = request.query.get("session", "").strip()
    try:
        data = await request.json()
    except ValueError:
        return web.json_response({"error": "Expected a JSON object."}, status=400)
    if not session or not isinstance(data, dict) or type(data.get("index")) is not int or type(data.get("include_in_context")) is not bool:
        return web.json_response({"error": "Expected a session, turn index, and inclusion setting."}, status=400)
    found = await asyncio.to_thread(SessionHistory.set_included, session, data["index"], data["include_in_context"])
    if not found:
        return web.json_response({"error": "Session turn not found."}, status=404)
    return web.Response(status=204)


async def _has_model(session, server_url, model):
    if model in await _list_models(session, server_url):
        return True

    # Let Ollama resolve aliases and validate names that aren't listed verbatim.
    async with session.post(f"{server_url}/api/show", json={"model": model}, allow_redirects=False) as response:
        result = await _read_json(response)
        if response.status == 200 and result is not None:
            return True
        error = (result or {}).get("error")
        if response.status == 404 and error:
            return False
        raise RuntimeError(f"Ollama could not check model {model}: {error or f'HTTP {response.status}'}")


class _OllamaVisionError(RuntimeError):
    pass


def _raise_chat_error(error: str | None) -> None:
    if error == "Multimodal data provided, but model does not support multimodal requests.":
        raise _OllamaVisionError(f"Ollama: {error}")
    if error:
        raise RuntimeError(f"Ollama: {error}")


async def _post_chat(session, server_url: str, payload: _ChatPayload):
    request_options = {}
    if payload.stream:
        request_options["timeout"] = aiohttp.ClientTimeout(total=_CHAT_TOTAL_TIMEOUT, sock_connect=5, sock_read=_CHAT_START_TIMEOUT)
    async with session.post(f"{server_url}/api/chat", json=payload.to_dict(), allow_redirects=False, **request_options) as response:
        # stream = true
        if payload.stream and 200 <= response.status < 300:
            return await _read_chat_stream(response)
        # normal json
        result = await _read_json(response)
        _raise_chat_error(result.get("error") if result else None)
        if not 200 <= response.status < 300:
            raise RuntimeError(f"Ollama returned HTTP {response.status}. Check the server URL and model tag.")
        if result is None:
            raise RuntimeError("Ollama returned an invalid chat response.")
        return result


async def _read_chat_stream(response: aiohttp.ClientResponse) -> dict[str, Any]:
    content: list[str] = []
    thinking: list[str] = []
    tool_calls = []
    timeout = _CHAT_START_TIMEOUT
    while line := await asyncio.wait_for(response.content.readline(), timeout=timeout):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise RuntimeError("Ollama returned an invalid chat stream event.") from None
        if not isinstance(event, dict):
            raise RuntimeError("Ollama returned an invalid chat stream event.")
        _raise_chat_error(event.get("error"))
        message = event.get("message", {})
        if not isinstance(message, dict):
            raise RuntimeError("Ollama returned an invalid chat stream message.")
        content.append(message.get("content", ""))
        thinking.append(message.get("thinking") or "")
        tool_calls.extend(message.get("tool_calls") or ())
        if event.get("done") is True:
            assistant: ChatMessage = {"role": "assistant", "content": "".join(content), "thinking": "".join(thinking)}
            if tool_calls:
                assistant["tool_calls"] = tool_calls
            return {**event, "message": assistant}
        timeout = _CHAT_IDLE_TIMEOUT

    raise RuntimeError("Ollama closed the chat stream before reporting completion.")


async def _pull_model(session, server_url, model):
    progress = ProgressBar(100)
    progress.update_absolute(0)
    async with session.post(f"{server_url}/api/pull", json={"model": model, "stream": True},
                            allow_redirects=False) as response:
        if not 200 <= response.status < 300:
            result = await _read_json(response)
            error = (result or {}).get("error") or f"HTTP {response.status}"
            raise RuntimeError(f"Ollama could not download {model}: {error}")

        succeeded = False
        async for line in response.content:
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                raise RuntimeError(f"Ollama returned invalid download progress for {model}.") from None
            if not isinstance(event, dict):
                raise RuntimeError(f"Ollama returned invalid download progress for {model}.")
            if event.get("error"):
                raise RuntimeError(f"Ollama could not download {model}: {event['error']}")
            if event.get("status") == "success":
                succeeded = True
            total = event.get("total", 0)
            completed = event.get("completed", 0)
            if type(total) is not int or type(completed) is not int or min(total, completed) < 0:
                raise RuntimeError(f"Ollama returned invalid download progress for {model}.")
            if total > 0:
                progress.update_absolute(min(99, completed * 100 // total))
    if not succeeded:
        raise RuntimeError(f"Ollama ended the download of {model} before reporting success.")
    progress.update_absolute(100)


async def _ollama_chat(server_url: str, payload: _ChatPayload):
    server_url = _server_url(server_url)
    base_url = urlsplit(server_url)

    timeout = aiohttp.ClientTimeout(total=None, sock_connect=5, sock_read=600)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            model = payload.model
            if not await _has_model(session, server_url, model):
                await _pull_model(session, server_url, model)
            return await _post_chat(session, server_url, payload)
    except TimeoutError as exc:
        raise RuntimeError(f"Ollama request timed out at {base_url.hostname}.") from exc
    except aiohttp.ClientError as exc:
        raise RuntimeError(f"Ollama request failed at {base_url.hostname}: {exc}") from exc


_CallResult = TypeVar("_CallResult")


async def _run_interruptible(call: Callable[..., Coroutine[Any, Any, _CallResult]], *args: Any) -> _CallResult:
    throw_exception_if_processing_interrupted()
    request = asyncio.create_task(call(*args))
    try:
        while not request.done():
            await asyncio.wait((request,), timeout=0.25)
            throw_exception_if_processing_interrupted()
        return request.result()
    finally:
        if not request.done():
            request.cancel()
        await asyncio.gather(request, return_exceptions=True)


async def _chat_response(server_url: str, payload: _ChatPayload, thinking: str) -> _ChatResponse:
    if thinking != "default":
        payload.think = {"off": False, "on": True}.get(thinking, thinking)
    result = await _ollama_chat(server_url, payload)
    message = result.get("message")
    if not isinstance(message, dict) or not isinstance(content := message.get("content"), str):
        raise RuntimeError("Ollama's chat response is missing the generated text.")

    durations = [
        ("total", "total_duration"),
        ("load", "load_duration"),
        ("prompt", "prompt_eval_duration"),
        ("generation", "eval_duration"),
    ]
    timing = ", ".join(f"{label} {result[key] / 1e9:.2f}s" for label, key in durations
                       if type(result.get(key)) in (int, float))
    return _ChatResponse(
        content=content,
        thinking=message.get("thinking", ""),
        tool_calls=message.get("tool_calls") or [],
        truncated=result.get("done_reason") == "length",
        timing=timing,
        message=message,
    )


def _show_agent_progress(text: str) -> None:
    context = get_executing_context()
    if context is not None:
        client_id = get_progress_state().client_id
        if client_id is not None:
            PromptServer.instance.send_progress_text(text, context.node_id, sid=client_id)


async def _agent_chat(server_url: str, payload: _ChatPayload, thinking: str,
                      providers: list[MCPToolProvider] | None, max_tool_calls: int, session: str) -> io.NodeOutput:
    async with SessionHistory.open(session) as history, AsyncExitStack() as stack:
        # tools so we can call later by name if llm want to call tools
        tools = {}
        # definitions for llm
        definitions = []

        # get tools from mcp nodes
        if providers:
            _show_agent_progress("Discovering MCP tools…")
        for provider in providers or ():
            entries = await stack.enter_async_context(provider.open_tools())
            for definition, invoke in entries:
                base = re.sub(r"[^A-Za-z0-9_-]", "_", definition["name"])[:64] or "tool"
                name = base
                index = 2
                while name in tools:
                    suffix = f"_{index}"
                    name = base[:64 - len(suffix)] + suffix
                    index += 1
                definitions.append({"type": "function", "function": {**definition, "name": name}})
                tools[name] = invoke
        if definitions:
            payload.tools = definitions
        _logger.info("Ollama Agent turn started (available MCP tools = %d).", len(tools))

        remaining = max_tool_calls
        limit_reached = False
        messages = payload.messages
        messages[-1:-1] = history.messages() # append the history message after the system prompt
        turn_start = len(messages) - 1
        while True:
            _show_agent_progress("Tool limit reached. Waiting for the final reply…" if limit_reached else "Waiting for Ollama…")
            try:
                response = await _chat_response(server_url, payload, thinking)
            except _OllamaVisionError as exc:
                raise RuntimeError("The selected Ollama model cannot process images. Select a vision model or run without images from inputs, history, or MCP tools.") from exc
            reply = response.content
            if reply:
                _logger.info("[Ollama Agent] %s", reply)
            if not response.tool_calls or payload.tools is None:
                if limit_reached:
                    status = "tool_limit"
                    reply = reply or "Tool call limit reached."
                else:
                    reply = "truncated" if response.truncated else reply
                    status = "truncated" if response.truncated else "complete"

                if not response.truncated:
                    throw_exception_if_processing_interrupted()
                    history.append_turn([*messages[turn_start:], {"role": "assistant", "content": reply}])

                _logger.info("Ollama Agent finished with status %s.", status)
                _show_agent_progress({"complete": "Complete", "truncated": "Reply truncated", "tool_limit": "Tool call limit reached"}[status])
                return io.NodeOutput(reply, status, ui={"ollama_session": [history.name]})

            messages.append(response.message)
            for call in response.tool_calls:
                function = call["function"]
                name, arguments = function["name"], function.get("arguments", {})
                if remaining <= 0:
                    limit_reached = True
                    tool_message = {"content": json.dumps({"error": "tool_limit_reached", "arguments": arguments})}
                else:
                    remaining -= 1
                    invoke = tools.get(name)
                    if invoke is None or not isinstance(arguments, dict):
                        tool_message = {"content": json.dumps({"error": "Unknown tool or invalid arguments.", "arguments": arguments})}
                    else:
                        _logger.info("Ollama Agent calling MCP tool %s.", name)
                        _show_agent_progress(f"Calling {name} ({max_tool_calls - remaining}/{max_tool_calls})…")
                        tool_message = await invoke(arguments)
                tool_message = {**tool_message, "role": "tool", "tool_name": name}
                if isinstance(call_id := call.get("id"), str) and call_id:
                    tool_message["tool_call_id"] = call_id
                messages.append(tool_message)
            if limit_reached:
                payload.tools = None
                instruction = ("The tool call limit was reached. Give a final reply that states what the tool results "
                               "confirmed and explicitly lists any unfinished work.")
                if messages[0]["role"] == "system":
                    messages[0] = {"role": "system", "content": messages[0]["content"] + "\n\n" + instruction}
                else:
                    messages.insert(0, {"role": "system", "content": instruction})
                    turn_start += 1
