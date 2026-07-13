"""
kodo: минималистичный кодинг-агент для терминала.

Не библиотека и не фреймворк. Один файл, который показывает,
из каких инженерных решений складывается рабочий агент:
реестр инструментов, права на выполнение команд, диффы,
чекпоинты через git, управление контекстом и планирование.
"""

import difflib
import inspect
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import anthropic
from pydantic import create_model

MODEL = "claude-sonnet-4-6"
MAX_TOKENS = 8192
CONTEXT_BUDGET = 120_000   # входных токенов, после которых сжимаем историю
OUTPUT_LIMIT = 8_000       # символов вывода инструмента, дальше режем
WORKDIR = Path.cwd()


# ---------------------------------------------------------------------------
# Реестр инструментов
# ---------------------------------------------------------------------------

@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    handler: Callable


REGISTRY: dict[str, Tool] = {}


def tool(fn: Callable) -> Callable:
    """Декоратор: превращает обычную функцию в инструмент агента.

    JSON-схема аргументов генерируется из аннотаций типов,
    описание берётся из docstring. Никакого ручного JSON.
    """
    sig = inspect.signature(fn)
    fields = {}
    for pname, param in sig.parameters.items():
        annotation = param.annotation
        if annotation is inspect.Parameter.empty:
            annotation = str
        default = param.default
        if default is inspect.Parameter.empty:
            default = ...
        fields[pname] = (annotation, default)
    schema = create_model(f"{fn.__name__}_input", **fields).model_json_schema()
    schema.pop("title", None)
    REGISTRY[fn.__name__] = Tool(
        name=fn.__name__,
        description=inspect.getdoc(fn) or "",
        input_schema=schema,
        handler=fn,
    )
    return fn


# ---------------------------------------------------------------------------
# Вспомогательное: пути, подтверждения, git-чекпоинты
# ---------------------------------------------------------------------------

def resolve(path: str) -> Path:
    """Не даём агенту выйти за пределы рабочей директории."""
    p = (WORKDIR / path).resolve()
    if not p.is_relative_to(WORKDIR):
        raise ValueError(f"путь {path!r} выходит за пределы проекта")
    return p


def approve(question: str) -> bool:
    answer = input(f"\n\033[91m{question}\033[0m [y/N] ").strip().lower()
    return answer in ("y", "yes", "д", "да")


def git(*args: str) -> str:
    res = subprocess.run(
        ["git", *args], capture_output=True, text=True, cwd=WORKDIR
    )
    return (res.stdout + res.stderr).strip()


def checkpoint(label: str) -> None:
    """Снимок состояния проекта перед каждым изменением."""
    if not (WORKDIR / ".git").exists():
        return
    git("add", "-A")
    git("commit", "--no-verify", "--allow-empty",
        "-m", f"kodo: чекпоинт перед '{label}'")


def show_diff(old: str, new: str, path: str) -> str:
    diff = difflib.unified_diff(
        old.splitlines(keepends=True),
        new.splitlines(keepends=True),
        fromfile=f"a/{path}", tofile=f"b/{path}",
    )
    return "".join(diff)


# ---------------------------------------------------------------------------
# Инструменты: чтение и поиск
# ---------------------------------------------------------------------------

@tool
def read_file(path: str, offset: int = 0, limit: int = 400) -> str:
    """Прочитать текстовый файл. Строки нумеруются с единицы.
    Для больших файлов используй offset и limit, не читай всё подряд."""
    lines = resolve(path).read_text(
        encoding="utf-8", errors="replace"
    ).splitlines()
    chunk = lines[offset:offset + limit]
    body = "\n".join(
        f"{offset + i + 1}| {line}" for i, line in enumerate(chunk)
    )
    if offset + limit < len(lines):
        body += f"\n... показано не всё, в файле {len(lines)} строк"
    return body or "(файл пуст)"


@tool
def glob_files(pattern: str) -> str:
    """Найти файлы по glob-шаблону, например '**/*.py'.
    Результат отсортирован по дате изменения, свежие сверху."""
    hits = [
        p for p in WORKDIR.glob(pattern)
        if p.is_file() and ".git" not in p.parts
    ]
    hits.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    listing = "\n".join(str(p.relative_to(WORKDIR)) for p in hits[:200])
    return listing or "ничего не найдено"


@tool
def grep(pattern: str, glob: str = "**/*") -> str:
    """Поиск регулярного выражения по содержимому файлов проекта.
    Возвращает строки в формате файл:номер:текст."""
    rx = re.compile(pattern)
    out: list[str] = []
    for p in WORKDIR.glob(glob):
        if not p.is_file() or ".git" in p.parts:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for n, line in enumerate(text.splitlines(), 1):
            if rx.search(line):
                out.append(f"{p.relative_to(WORKDIR)}:{n}: {line.strip()}")
                if len(out) >= 100:
                    return "\n".join(out) + "\n... слишком много совпадений, уточни запрос"
    return "\n".join(out) or "совпадений нет"


# ---------------------------------------------------------------------------
# Инструменты: изменение файлов (дифф + подтверждение + чекпоинт)
# ---------------------------------------------------------------------------

@tool
def edit_file(path: str, old_str: str, new_str: str) -> str:
    """Заменить фрагмент old_str на new_str в файле.
    old_str обязан встречаться в файле ровно один раз, включая отступы.
    Пустой old_str создаёт новый файл с содержимым new_str."""
    target = resolve(path)

    if old_str == "":
        if target.exists():
            return "ошибка: файл уже существует, передай непустой old_str"
        print(show_diff("", new_str, path))
        if not approve(f"Создать {path}?"):
            return "пользователь отклонил создание файла"
        checkpoint(f"создание {path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(new_str, encoding="utf-8")
        return "файл создан"

    text = target.read_text(encoding="utf-8")
    count = text.count(old_str)
    if count != 1:
        return (f"ошибка: old_str найден {count} раз(а), нужен ровно один. "
                "Возьми фрагмент побольше, чтобы он стал уникальным")

    new_text = text.replace(old_str, new_str, 1)
    print(show_diff(text, new_text, path))
    if not approve(f"Применить правку к {path}?"):
        return "пользователь отклонил правку, спроси его, что не так"
    checkpoint(f"правка {path}")
    target.write_text(new_text, encoding="utf-8")
    return "правка применена"


# ---------------------------------------------------------------------------
# Инструменты: shell с моделью разрешений
# ---------------------------------------------------------------------------

SAFE_PREFIXES = (
    "ls", "cat", "head", "tail", "wc", "file", "du",
    "git status", "git diff", "git log", "git show",
    "python", "pytest", "pip list", "pip show",
    "node", "npm test", "npm run",
)
BLOCKED_MARKERS = ("sudo", "rm -rf /", "mkfs", "shutdown", "reboot", ":(){")


@tool
def run_command(command: str, timeout: int = 60) -> str:
    """Выполнить shell-команду в директории проекта.
    Запускай тесты и линтеры после правок. Не запускай интерактивные
    команды и долгие процессы вроде dev-серверов."""
    if any(marker in command for marker in BLOCKED_MARKERS):
        return "команда заблокирована политикой безопасности"
    if not command.strip().startswith(SAFE_PREFIXES):
        if not approve(f"Агент хочет выполнить: {command}\nРазрешить?"):
            return "пользователь запретил выполнение этой команды"
    try:
        res = subprocess.run(
            command, shell=True, capture_output=True,
            text=True, timeout=timeout, cwd=WORKDIR,
        )
    except subprocess.TimeoutExpired:
        return f"команда не уложилась в {timeout} секунд и была остановлена"
    out = (res.stdout + res.stderr).strip()
    if len(out) > OUTPUT_LIMIT:
        half = OUTPUT_LIMIT // 2
        out = out[:half] + "\n... середина вывода обрезана ...\n" + out[-half:]
    return f"код возврата: {res.returncode}\n{out or '(пустой вывод)'}"


# ---------------------------------------------------------------------------
# Инструменты: план
# ---------------------------------------------------------------------------

@tool
def update_plan(steps: list[str], done: list[int] = []) -> str:
    """Обновить план работы. steps: список шагов, done: индексы
    выполненных шагов, считая с нуля. Вызывай перед началом сложной
    задачи и после каждого завершённого шага."""
    lines = [
        ("[x] " if i in done else "[ ] ") + step
        for i, step in enumerate(steps)
    ]
    print("\n\033[95mплан\033[0m:\n" + "\n".join(lines))
    return "план обновлён, продолжай"


# ---------------------------------------------------------------------------
# Системный промпт и память проекта
# ---------------------------------------------------------------------------

def build_system_prompt() -> str:
    base = (
        "Ты кодинг-агент kodo, работаешь в терминале в директории проекта.\n"
        "Правила:\n"
        "1. Сначала изучи код: ищи через grep и glob_files, читай через "
        "read_file. Не правь то, чего не видел.\n"
        "2. Для задач из нескольких шагов сразу составь план через "
        "update_plan и отмечай прогресс после каждого шага.\n"
        "3. Правки делай минимальными. Стиль проекта важнее твоих привычек.\n"
        "4. После правок запускай тесты, если они есть в проекте.\n"
        "5. Если пользователь отклонил правку, уточни у него причину, "
        "а не повторяй то же самое.\n"
        "6. Отвечай кратко и по делу, без пересказа своих же действий."
    )
    memory = WORKDIR / "AGENT.md"
    if memory.exists():
        base += ("\n\nПамять проекта из AGENT.md, учитывай её:\n"
                 + memory.read_text(encoding="utf-8"))
    return base


# ---------------------------------------------------------------------------
# Агент: цикл, инструменты, сжатие контекста
# ---------------------------------------------------------------------------

class Agent:
    def __init__(self, client: anthropic.Anthropic):
        self.client = client
        self.system = build_system_prompt()
        self.history: list[dict] = []
        self.last_input_tokens = 0

    def tool_specs(self) -> list[dict]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "input_schema": t.input_schema,
            }
            for t in REGISTRY.values()
        ]

    def call_model(self):
        reply = self.client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=self.system,
            messages=self.history,
            tools=self.tool_specs(),
        )
        self.last_input_tokens = reply.usage.input_tokens
        return reply

    def compact(self) -> None:
        """Сжимает старую часть истории в конспект.

        Вызывается только на границе хода пользователя, когда история
        заканчивается завершённым ответом ассистента. Резать историю
        внутри цикла инструментов нельзя: блок tool_use без парного
        tool_result ломает запрос к API.
        """
        if len(self.history) < 8:
            return
        head, tail = self.history[:-4], self.history[-4:]
        digest = self.client.messages.create(
            model=MODEL,
            max_tokens=2000,
            messages=head + [{
                "role": "user",
                "content": (
                    "Сожми наш диалог в конспект для продолжения работы: "
                    "цель, что уже сделано, какие файлы и как затронуты, "
                    "что осталось, какие были договорённости. Только факты."
                ),
            }],
        )
        summary = "".join(
            b.text for b in digest.content if b.type == "text"
        )
        self.history = [
            {"role": "user",
             "content": f"[конспект предыдущей части сессии]\n{summary}"},
            {"role": "assistant",
             "content": "Принял конспект, продолжаю с этого места."},
        ] + tail
        self.last_input_tokens = 0
        print("\033[90m[история сжата в конспект]\033[0m")

    def run_tool(self, name: str, args: dict) -> str:
        spec = REGISTRY.get(name)
        if spec is None:
            return f"неизвестный инструмент: {name}"
        pretty = json.dumps(args, ensure_ascii=False)
        print(f"\033[92m→ {name}\033[0m {pretty[:200]}")
        try:
            return str(spec.handler(**args))
        except Exception as exc:
            # Ошибка уходит модели, а не роняет процесс: агент умеет
            # читать сообщения об ошибках и менять стратегию.
            return f"ошибка инструмента {name}: {exc}"

    def turn(self, user_input: str) -> None:
        if self.last_input_tokens > CONTEXT_BUDGET:
            self.compact()
        self.history.append({"role": "user", "content": user_input})

        while True:
            reply = self.call_model()
            self.history.append(
                {"role": "assistant", "content": reply.content}
            )
            results = []
            for block in reply.content:
                if block.type == "text" and block.text.strip():
                    print(f"\n\033[93mkodo\033[0m: {block.text}")
                elif block.type == "tool_use":
                    results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": self.run_tool(block.name, block.input),
                    })
            if not results:
                return  # модель закончила ход, слово за пользователем
            self.history.append({"role": "user", "content": results})


# ---------------------------------------------------------------------------
# REPL
# ---------------------------------------------------------------------------

def main() -> None:
    client = anthropic.Anthropic()  # ключ берётся из ANTHROPIC_API_KEY
    agent = Agent(client)
    print("kodo готов. /undo откатит последнюю правку, ctrl-d для выхода")

    while True:
        try:
            user_input = input("\n\033[94mвы\033[0m: ").strip()
        except EOFError:
            print("\nдо встречи")
            break
        if not user_input:
            continue
        if user_input == "/undo":
            print(git("reset", "--hard", "HEAD") or "откатывать нечего")
            continue
        agent.turn(user_input)


if __name__ == "__main__":
    main()
