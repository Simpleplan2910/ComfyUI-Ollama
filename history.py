import asyncio
import hashlib
import json
import os
from collections.abc import AsyncGenerator, Iterable, Iterator
from contextlib import asynccontextmanager
from itertools import chain
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from weakref import WeakValueDictionary

from folder_paths import is_within_directory

from .models import ChatMessage, HistoryTurn


SESSIONS_DIRECTORY = Path(__file__).with_name("sessions")
_session_locks: WeakValueDictionary[tuple[asyncio.AbstractEventLoop, Path], asyncio.Lock] = WeakValueDictionary()
_history_file_lock = Lock()

class SessionHistory:
    def __init__(self, name: str, path: Path | None = None) -> None:
        self.name = name
        self.path = path
        with _history_file_lock:
            self._turns = list(_read_turns(path)) if path is not None else []

    @classmethod
    @asynccontextmanager
    async def open(cls, session: str) -> AsyncGenerator["SessionHistory", None]:
        name = session.strip()
        if not name:
            yield cls(name)
            return

        path = _session_path(name)
        key = (asyncio.get_running_loop(), path)
        lock = _session_locks.get(key)
        if lock is None:
            lock = _session_locks[key] = asyncio.Lock()
        async with lock:
            yield cls(name, path)

    @staticmethod
    def list_sessions() -> list[str]:
        names = []
        for path in SESSIONS_DIRECTORY.glob("*.jsonl"):
            if not is_within_directory(SESSIONS_DIRECTORY, path):
                continue
            try:
                with _history_file_lock, path.open(encoding="utf-8") as file:
                    first_line = next((line for line in file if line.strip()), "null")
                record = json.loads(first_line)
                name = record.get("session") if isinstance(record, dict) else None
                if isinstance(name, str) and name and _session_path(name) == path:
                    names.append(name)
            except (OSError, ValueError):
                continue
        return sorted(names, key=str.casefold)

    @staticmethod
    def preview(session: str) -> list[dict[str, str | bool]]:
        name = session.strip()
        if not name:
            return []
        with _history_file_lock:
            return [
                {
                    "prompt": turn["messages"][0]["content"],
                    "reply": turn["messages"][-1]["content"],
                    "include_in_context": turn.get("include_in_context", True),
                }
                for turn in _read_turns(_session_path(name))
            ]

    @staticmethod
    def set_included(session: str, index: int, included: bool) -> bool:
        path = _session_path(session)
        with _history_file_lock:
            # History is append-only, so each record keeps its position.
            lines = list(_read_lines(path))
            if not 0 <= index < len(lines):
                return False
            turn = json.loads(lines[index])
            if turn.get("include_in_context", True) != included:
                turn["include_in_context"] = included
                lines[index] = json.dumps(turn, ensure_ascii=False) + "\n"
                _write_lines(path, lines)
        return True

    def messages(self) -> list[ChatMessage]:
        return [message for turn in self._turns if turn.get("include_in_context", True) for message in turn["messages"]]

    def append_turn(self, messages: list[ChatMessage]) -> None:
        if self.path is None:
            return
        turn: HistoryTurn = {
            "session": self.name,
            "messages": messages,
            "include_in_context": True,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _history_file_lock:
            # A checkbox may have changed since the conversation was loaded.
            line = json.dumps(turn, ensure_ascii=False) + "\n"
            _write_lines(self.path, chain(_read_lines(self.path), (line,)))
        self._turns.append(turn)


def _session_path(name: str) -> Path:
    filename = hashlib.sha256(name.encode("utf-8")).hexdigest() + ".jsonl"
    path = SESSIONS_DIRECTORY / filename
    if not is_within_directory(SESSIONS_DIRECTORY, path):
        raise ValueError("Ollama Agent history must stay inside its sessions folder.")
    return path


def _read_turns(path: Path) -> Iterator[HistoryTurn]:
    for line in _read_lines(path):
        yield json.loads(line)


def _read_lines(path: Path) -> Iterator[str]:
    try:
        with path.open(encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    yield line if line.endswith("\n") else line + "\n"
    except FileNotFoundError:
        return


def _write_lines(path: Path, lines: Iterable[str]) -> None:
    temp_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                                suffix=".tmp", delete=False) as file:
            temp_path = Path(file.name)
            file.writelines(lines)
            file.flush()
            os.fsync(file.fileno())
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
