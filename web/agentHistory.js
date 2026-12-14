import { api } from "../../scripts/api.js";
import { app } from "../../scripts/app.js";

const stylesheet = document.createElement("link");
stylesheet.rel = "stylesheet";
stylesheet.href = new URL("./agentHistory.css", import.meta.url).href;
document.head.append(stylesheet);

const pendingSaves = new Set();

app.registerExtension({
    name: "ollama-text-preview.agentHistory",
    nodeCreated(node) {
        if (node.comfyClass === "OllamaAgent") {
            node.addWidget("button", "View history", null, () => openHistory(node), { serialize: false });
        } else if (node.comfyClass === "OllamaHistory") {
            addHistoryWidgets(node);
        }
    },
});

function openHistory(agent) {
    const graph = agent.graph;
    if (!graph) return;

    const linked = agent.inputs?.some(input => input.name === "session" && input.link != null);
    const session = linked ? "" : agent.widgets.find(widget => widget.name === "session")?.value?.trim() ?? "";
    let history = graph.findNodesByType("OllamaHistory").find(node => node.properties.session === session);
    if (!history) {
        history = window.LiteGraph.createNode("OllamaHistory");
        history.properties.session = session;
        history.pos = [agent.pos[0] + agent.size[0] + 40, agent.pos[1]];
        graph.add(history);
    }
    history.widgets.find(widget => widget.name === "Refresh history").callback();
    app.canvas.selectNode(history);
    app.canvas.centerOnNode(history);
}

function addHistoryWidgets(node) {
    const list = document.createElement("div");
    list.className = "ollama-history-turns";
    list.tabIndex = 0;
    list.dataset.captureWheel = "true";
    list.setAttribute("role", "region");

    let request;
    let renderedSession;
    function refreshHistory() {
        request?.abort();

        const session = node.properties.session ?? "";
        list.title = session;
        list.setAttribute("aria-label", session ? `History for ${session}` : "Session history");
        if (renderedSession !== session) {
            renderedSession = undefined;
            list.textContent = session ? "Loading history…" : "Set a session on the Agent, then click View history.";
        }
        if (session) load(session);
    }

    async function load(session) {
        request = new AbortController();
        const { signal } = request;
        const route = "/ollama-text-preview/session-history?" + new URLSearchParams({ session });
        try {
            await Promise.all(pendingSaves);
            if (signal.aborted) return;
            const response = await api.fetchApi(route, { signal });
            if (!response.ok) throw new Error("Could not load history");
            const turns = await response.json();
            if (signal.aborted) return;

            const refresh = renderedSession === session && list.firstElementChild;
            const expanded = refresh ? Array.from(list.querySelectorAll("details"), entry => entry.open) : [];
            const scrollTop = list.scrollTop;
            if (turns.length) {
                const entries = document.createDocumentFragment();
                turns.forEach((turn, index) => {
                    entries.append(historyEntry(turn, index, route, expanded[index] ?? (index === turns.length - 1)));
                });
                list.replaceChildren(entries);
                list.scrollTop = refresh ? scrollTop : list.lastElementChild.offsetTop;
            } else {
                list.textContent = "No saved turns yet.";
            }
            renderedSession = session;
        } catch {
            if (!signal.aborted) {
                renderedSession = undefined;
                list.textContent = "Could not load session history.";
            }
        }
    }

    node.isVirtualNode = true;
    node.addWidget("button", "Refresh history", null, refreshHistory, { serialize: false });
    const widget = node.addDOMWidget("history", "ollama-history", list, {
        serialize: false,
        getMinHeight: () => 150,
    });
    const configure = node.onConfigure;
    node.onConfigure = function (data) {
        configure?.call(this, data);
        // Older workflows stored the session in the first widget.
        const oldSession = data.widgets_values?.[0];
        if (this.properties.session === undefined && typeof oldSession === "string") {
            this.properties.session = oldSession.trim();
        }
        refreshHistory();
    };
    function onExecuted(event) {
        const session = node.properties.session;
        if (session && event.detail?.output?.ollama_session?.[0] === session) refreshHistory();
    }
    api.addEventListener("executed", onExecuted);
    const remove = widget.onRemove.bind(widget);
    widget.onRemove = () => {
        request?.abort();
        api.removeEventListener("executed", onExecuted);
        remove();
    };
    node.setSize([Math.max(360, node.size[0]), Math.max(260, node.computeSize()[1])]);
    refreshHistory();
}

function historyEntry({ prompt, reply, include_in_context }, index, route, open) {
    const entry = document.createElement("article");
    const details = document.createElement("details");
    details.open = open;
    const summary = document.createElement("summary");
    summary.textContent = prompt.trim() || "Empty prompt";
    const transcript = document.createElement("div");
    transcript.className = "ollama-history-transcript";
    transcript.append(message("You", prompt), message("Assistant", reply));
    details.append(summary, transcript);

    const label = document.createElement("label");
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.checked = include_in_context;
    checkbox.setAttribute("aria-label", `Include turn ${index + 1} in context`);
    label.append(checkbox, "Include in context");

    const status = document.createElement("span");
    status.setAttribute("role", "status");
    checkbox.onchange = () => {
        const save = saveInclusion(route, index, checkbox, status);
        pendingSaves.add(save);
        save.then(() => pendingSaves.delete(save));
    };

    entry.append(label, details, status);
    return entry;
}

async function saveInclusion(route, index, checkbox, status) {
    const included = checkbox.checked;
    checkbox.disabled = true;
    status.textContent = "Saving…";
    try {
        const response = await api.fetchApi(route, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ index, include_in_context: included }),
        });
        if (!response.ok) throw new Error("Could not save selection");
        status.textContent = "";
    } catch {
        checkbox.checked = !included;
        status.textContent = "Could not save. Try again.";
    } finally {
        checkbox.disabled = false;
    }
}

function message(speaker, content) {
    const block = document.createElement("div");
    const label = document.createElement("strong");
    const text = document.createElement("p");
    label.textContent = speaker;
    text.textContent = content;
    block.append(label, text);
    return block;
}
