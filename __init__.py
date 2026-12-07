import asyncio
import json
from urllib.parse import urlsplit

import aiohttp
from aiohttp import web

from comfy.model_management import throw_exception_if_processing_interrupted
from comfy.utils import ProgressBar
from comfy_api.latest import ComfyExtension, io
from comfy_api_nodes.util.conversions import tensor_to_base64_string
from server import PromptServer


WEB_DIRECTORY = "./web"
DEFAULT_SERVER_URL = "http://127.0.0.1:11434"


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


async def _post_chat(session, server_url, payload):
    async with session.post(f"{server_url}/api/chat", json=payload, allow_redirects=False) as response:
        result = await _read_json(response)
        error = result.get("error") if result else None
        if error:
            raise RuntimeError(f"Ollama: {error}")
        if not 200 <= response.status < 300:
            raise RuntimeError(f"Ollama returned HTTP {response.status}. Check the server URL and model tag.")
        if result is None:
            raise RuntimeError("Ollama returned an invalid chat response.")
        return result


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


async def _ollama_chat(server_url, payload):
    server_url = _server_url(server_url)
    base_url = urlsplit(server_url)

    timeout = aiohttp.ClientTimeout(total=None, sock_connect=5, sock_read=600)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            model = payload["model"]
            if not await _has_model(session, server_url, model):
                await _pull_model(session, server_url, model)
            return await _post_chat(session, server_url, payload)
    except TimeoutError as exc:
        raise RuntimeError(f"Ollama request timed out at {base_url.hostname}.") from exc
    except aiohttp.ClientError as exc:
        raise RuntimeError(f"Ollama request failed at {base_url.hostname}: {exc}") from exc


class OllamaGenerateText(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        sampling_options = [
            io.DynamicCombo.Option("model default", []),
            io.DynamicCombo.Option("custom", [
                io.Float.Input("temperature", default=0.7, min=0.0, max=2.0, step=0.01),
                io.Int.Input("top_k", default=20, min=0, max=1000),
                io.Float.Input("top_p", default=0.8, min=0.0, max=1.0, step=0.01),
                io.Float.Input("min_p", default=0.0, min=0.0, max=1.0, step=0.01),
                io.Float.Input("repeat_penalty", default=1.0, min=0.0, max=5.0, step=0.01),
                io.Float.Input("presence_penalty", default=1.5, min=-2.0, max=2.0, step=0.01),
            ]),
        ]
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
                io.DynamicCombo.Input("sampling_mode", options=sampling_options, display_name="Sampling Mode",
                                      extra_dict={"advanced": True}),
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
        user_message = {"role": "user", "content": prompt}
        if images:
            encoded_images = []
            for name in sorted(images, key=lambda name: int(name.removeprefix("image"))):
                image = images[name]
                if image.shape[0] != 1:
                    raise ValueError(f"{name} requires exactly one image, but received {image.shape[0]}. Connect each image to its own socket.")
                encoded_images.append(tensor_to_base64_string(image[0], total_pixels=None))
            user_message["images"] = encoded_images
        messages.append(user_message)

        options = {"num_predict": max_length}
        if num_ctx:
            options["num_ctx"] = num_ctx
        if draft_num_predict != -1:
            options["draft_num_predict"] = draft_num_predict
        if sampling_mode["sampling_mode"] == "custom":
            options.update({name: value for name, value in sampling_mode.items() if name != "sampling_mode"})
        if seed is not None:
            options["seed"] = seed

        payload = {"model": model, "messages": messages, "options": options, "stream": False}
        if thinking != "default":
            payload["think"] = {"off": False, "on": True}.get(thinking, thinking)
        keep_alive = keep_alive.strip()
        if keep_alive:
            payload["keep_alive"] = int(keep_alive) if keep_alive.removeprefix("-").isdecimal() else keep_alive

        throw_exception_if_processing_interrupted()
        request = asyncio.create_task(_ollama_chat(server_url, payload))
        try:
            while not request.done():
                await asyncio.wait((request,), timeout=0.25)
                throw_exception_if_processing_interrupted()
            result = request.result()
        finally:
            if not request.done():
                request.cancel()
            await asyncio.gather(request, return_exceptions=True)
        message = result.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise RuntimeError("Ollama's chat response is missing the generated text.")
        reasoning = message.get("thinking", "")
        if not isinstance(reasoning, str):
            raise RuntimeError("Ollama returned invalid thinking text.")

        durations = [
            ("total", "total_duration"),
            ("load", "load_duration"),
            ("prompt", "prompt_eval_duration"),
            ("generation", "eval_duration"),
        ]
        timing = ", ".join(f"{label} {result[key] / 1e9:.2f}s" for label, key in durations
                           if type(result.get(key)) in (int, float))
        return io.NodeOutput(message["content"], reasoning, timing)


class OllamaTextExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [OllamaGenerateText]


async def comfy_entrypoint() -> OllamaTextExtension:
    return OllamaTextExtension()
