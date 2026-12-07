# ComfyUI-Ollama

**Generate Text (Ollama)** sends a prompt and optional reference images to an Ollama server. It returns generated text for downstream ComfyUI nodes, along with separate strings for reasoning (when available) and timing.

## Requirements

- A recent ComfyUI installation with V3 custom node support.
- [Ollama](https://ollama.com/download) running on a server that ComfyUI can reach. The default address is `http://127.0.0.1:11434`.
- An Ollama model that supports chat. Use a vision model if you connect images.

## Setup

1. Place this repository in `ComfyUI/custom_nodes/ComfyUI-Ollama` and restart ComfyUI.
2. Add **Generate Text (Ollama)** from the **text** category.
3. Start typing in **model** to enter a tag, or focus the field to see models installed on the selected server. If the tag is missing, Ollama downloads it when you run the workflow. Download progress appears on the node.
4. Enter a **prompt**. To use a different Ollama server, change **server_url** in the advanced inputs.

## Starter workflow

```text
Generate Text (Ollama) → generated_text → Preview as Text
```

1. Set **model** to `qwen3.5:2b` and **prompt** to `Explain what a latent image is in two sentences.`
2. Connect **generated_text** to the **source** input of **Preview as Text** and run the workflow.
3. To describe a picture, connect **Load Image** to **image1** and change the prompt to `Describe this image in two sentences.` Each image socket accepts one image.

Use **max_length** to cap generated tokens. Set **keep_alive** to `5m` if you want Ollama to keep the model loaded between runs.
