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
        const picker = addPicker(node, {
            fieldName: "model",
            placeholder: "Model tag",
            getRoute() {
                if (node.inputs?.some(slot => slot.name === "server_url" && slot.link != null)) return;
                const serverUrl = node.widgets.find(widget => widget.name === "server_url").value;
                const query = new URLSearchParams({ server_url: serverUrl });
                return `/ollama-text-preview/local-models?${query}`;
            },
        });
        if (!picker) return;

        function stepButton(direction) {
            const button = document.createElement("button");
            button.type = "button";
            button.textContent = direction < 0 ? "‹" : "›";
            button.setAttribute("aria-label", direction < 0 ? "Previous model" : "Next model");
            button.onclick = () => picker.loadChoices(direction);
            return button;
        }
        picker.field.prepend(stepButton(-1));
        picker.field.append(stepButton(1));
    },
});

app.registerExtension({
    name: "ollama-text-preview.sessionPicker",
    nodeCreated(node) {
        if (node.comfyClass !== "OllamaAgent") return;
        const picker = addPicker(node, {
            fieldName: "session",
            placeholder: "Session name",
            getRoute: () => "/ollama-text-preview/sessions",
        });
        if (picker) picker.label.style.paddingInlineStart = "8px";
    },
});

function addPicker(node, { fieldName, placeholder, getRoute }) {
    const index = node.widgets.findIndex(widget => widget.name === fieldName);
    if (index < 0) return;
    const original = node.widgets[index];
    const field = document.createElement("div");
    field.className = "ollama-model-field";
    const label = document.createElement("label");
    label.textContent = fieldName;
    const input = document.createElement("input");
    input.type = "text";
    input.value = original.value;
    input.placeholder = placeholder;
    input.setAttribute("aria-label", `Ollama ${fieldName}`);
    input.autocomplete = "off";
    label.append(input);
    field.append(label);

    node.widgets.splice(index, 1);
    original.onRemove?.();
    const widget = node.addDOMWidget(fieldName, `ollama-${fieldName}`, field, {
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
    async function loadChoices(direction = 0) {
        close();
        const route = getRoute();
        if (!route) return;
        request = new AbortController();
        const { signal } = request;
        const initial = input.value;
        try {
            const response = await api.fetchApi(route, { signal, cache: "no-store" });
            if (!response.ok) return;
            const choices = await response.json();
            if (signal.aborted || !input.isConnected) return;
            names = choices;
            if (direction && names.length) {
                const index = names.indexOf(input.value);
                const next = index < 0 ? (direction > 0 ? 0 : names.length - 1) : (index + direction + names.length) % names.length;
                widget.value = names[next];
                node.graph?.change();
                return;
            }
            show(input.value === initial ? "" : input.value);
        } catch {
            // Keep the field editable when suggestions are unavailable.
        }
    }
    input.onfocus = () => loadChoices();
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
    return { field, label, loadChoices };
}
