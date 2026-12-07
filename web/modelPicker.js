import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const stylesheet = document.createElement("link");
stylesheet.rel = "stylesheet";
stylesheet.href = new URL("./modelPicker.css", import.meta.url).href;
document.head.append(stylesheet);

app.registerExtension({
    name: "ollama-text-preview.modelPicker",
    nodeCreated(node) {
        if (node.comfyClass !== "OllamaGenerateText") return;
        const index = node.widgets.findIndex(widget => widget.name === "model");
        const original = node.widgets[index];
        const field = document.createElement("div");
        field.className = "ollama-model-field";
        const label = document.createElement("label");
        label.textContent = "model";
        const input = document.createElement("input");
        input.type = "text";
        input.value = original.value;
        input.placeholder = "Model tag";
        input.setAttribute("aria-label", "Ollama model");
        input.autocomplete = "off";
        label.append(input);
        function stepButton(direction) {
            const button = document.createElement("button");
            button.type = "button";
            button.textContent = direction < 0 ? "‹" : "›";
            button.setAttribute("aria-label", direction < 0 ? "Previous model" : "Next model");
            button.onclick = () => loadModels(direction);
            return button;
        }
        field.append(stepButton(-1), label, stepButton(1));

        node.widgets.splice(index, 1);
        original.onRemove?.();
        const widget = node.addDOMWidget("model", "ollama-model", field, {
            getValue: () => input.value,
            setValue: value => { input.value = value ?? ""; },
            getMinHeight: () => 24,
            getMaxHeight: () => 24,
        });
        node.widgets.splice(node.widgets.indexOf(widget), 1);
        node.widgets.splice(index, 0, widget);

        const menu = document.createElement("div");
        menu.popover = "manual";
        menu.className = "ollama-model-menu";
        let request;
        let names = [];
        function close() {
            request?.abort();
            menu.remove();
            names = [];
        }
        function show(filter = "") {
            menu.replaceChildren();
            for (const name of names) {
                if (!name.toLowerCase().includes(filter.toLowerCase())) continue;
                const option = document.createElement("button");
                option.type = "button";
                option.textContent = name;
                option.setAttribute("aria-pressed", String(name === input.value));
                option.onmousedown = event => event.preventDefault();
                option.onclick = () => {
                    widget.value = name;
                    node.graph?.change();
                    close();
                    input.blur();
                };
                menu.append(option);
            }
            if (!menu.childElementCount) {
                menu.remove();
                return;
            }
            const rect = field.getBoundingClientRect();
            menu.style.left = rect.left + "px";
            menu.style.top = rect.bottom + "px";
            menu.style.width = rect.width + "px";
            document.body.append(menu);
            menu.showPopover();
        }
        async function loadModels(direction = 0) {
            close();
            if (node.inputs?.some(slot => slot.name === "server_url" && slot.link != null)) return;
            const serverUrl = node.widgets.find(widget => widget.name === "server_url").value;
            const query = new URLSearchParams({ server_url: serverUrl });
            request = new AbortController();
            const { signal } = request;
            const initial = input.value;
            try {
                const response = await api.fetchApi(`/ollama-text-preview/local-models?${query}`, { signal, cache: "no-store" });
                if (!response.ok) return;
                const models = await response.json();
                if (signal.aborted || !input.isConnected) return;
                names = models;
                if (direction && names.length) {
                    const index = names.indexOf(input.value);
                    const next = index < 0 ? (direction > 0 ? 0 : names.length - 1) : (index + direction + names.length) % names.length;
                    widget.value = names[next];
                    node.graph?.change();
                    return;
                }
                show(input.value === initial ? "" : input.value);
            } catch {
                // Free-text entry also works while Ollama is offline.
            }
        }
        input.onfocus = () => loadModels();
        input.oninput = () => {
            widget.callback?.(input.value);
            node.graph?.change();
            show(input.value);
        };
        input.onblur = close;
        input.onkeydown = event => {
            if (event.key === "Escape") close();
        };
        const remove = widget.onRemove.bind(widget);
        widget.onRemove = () => { close(); remove(); };
    },
});
