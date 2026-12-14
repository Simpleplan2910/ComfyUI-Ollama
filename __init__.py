from comfy_api.latest import ComfyExtension, io

from .nodes import OllamaAgent, OllamaGenerateText, OllamaHistory, OllamaMCPServer, OllamaSkills

WEB_DIRECTORY = "./web"


class OllamaTextExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [OllamaGenerateText, OllamaSkills, OllamaMCPServer, OllamaAgent, OllamaHistory]


async def comfy_entrypoint() -> OllamaTextExtension:
    return OllamaTextExtension()
