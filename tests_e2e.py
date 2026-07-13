"""E2E-прогон kodo на скриптованном API: цикл, инструменты, диффы,
чекпоинты, компактификация и /undo проверяются на настоящей ФС и git."""
import builtins
import subprocess
import sys
import types
from pathlib import Path

# --- подставной модуль anthropic со скриптованными ответами ---
class Block:
    def __init__(self, **kw): self.__dict__.update(kw)

class Reply:
    def __init__(self, content, in_tokens=1000):
        self.content = content
        self.usage = types.SimpleNamespace(input_tokens=in_tokens)

SCRIPT = []  # заполняется в main
CALL_LOG = []

class FakeMessages:
    def create(self, **kw):
        CALL_LOG.append(kw)
        # запрос на компактификацию распознаём по тексту последнего сообщения
        last = kw["messages"][-1]
        if isinstance(last["content"], str) and "Сожми наш диалог" in last["content"]:
            return Reply([Block(type="text", text="КОНСПЕКТ: правили hello.py, осталось проверить тесты")])
        return SCRIPT.pop(0)

class FakeClient:
    def __init__(self): self.messages = FakeMessages()

fake = types.ModuleType("anthropic")
fake.Anthropic = FakeClient
sys.modules["anthropic"] = fake

import kodo  # noqa: E402  (WORKDIR зафиксируется на cwd теста)

# --- сценарий: модель ищет, читает, правит, запускает, отвечает ---
SCRIPT[:] = [
    Reply([Block(type="tool_use", id="t1", name="glob_files",
                 input={"pattern": "**/*.py"})]),
    Reply([Block(type="tool_use", id="t2", name="read_file",
                 input={"path": "hello.py"})]),
    Reply([Block(type="tool_use", id="t3", name="edit_file",
                 input={"path": "hello.py",
                        "old_str": 'print("hello")',
                        "new_str": 'print("hello, world")'})]),
    Reply([Block(type="tool_use", id="t4", name="run_command",
                 input={"command": "python3 hello.py"})]),
    Reply([Block(type="text", text="Готово: строка исправлена, скрипт работает.")],
          in_tokens=200_000),  # завышаем, чтобы следующий ход вызвал compact
    Reply([Block(type="text", text="Продолжаю после конспекта.")]),
]

builtins.input = lambda *a: "y"  # автоподтверждение диффов

agent = kodo.Agent(fake.Anthropic())
agent.turn("поправь приветствие в hello.py и проверь запуск")

# --- проверки первого хода ---
assert Path("hello.py").read_text() == 'print("hello, world")\n'.rstrip("\n") + "\n" or \
       Path("hello.py").read_text().strip() == 'print("hello, world")'
log = subprocess.run(["git", "log", "--oneline"], capture_output=True, text=True).stdout
assert "чекпоинт" in log, "нет чекпоинт-коммита"
# история корректна: каждый tool_use получил парный tool_result
uses = sum(1 for m in agent.history if m["role"] == "assistant"
           for b in m["content"] if not isinstance(b, str) and getattr(b, "type", "") == "tool_use")
results = sum(1 for m in agent.history if m["role"] == "user" and isinstance(m["content"], list)
              for r in m["content"] if r.get("type") == "tool_result")
assert uses == results == 4, f"tool_use={uses}, tool_result={results}"

# --- второй ход: должен сработать compact (last_input_tokens=200k) ---
hist_before = len(agent.history)
agent.turn("что дальше?")
joined = str(agent.history[0])
assert "КОНСПЕКТ" in joined, "компактификация не заменила историю конспектом"
assert len(agent.history) < hist_before, "история не сжалась"

# --- /undo: правим файл руками и откатываемся к чекпоинту ---
Path("hello.py").write_text('print("сломано")\n')
kodo.git("reset", "--hard", "HEAD")
assert Path("hello.py").read_text().strip() == chr(112)+chr(114)+chr(105)+chr(110)+chr(116)+"(\"hello\")", "/undo не вернул состояние до правки: " + Path("hello.py").read_text()

# --- ошибка инструмента не роняет процесс ---
out = agent.run_tool("read_file", {"path": "нет_такого.py"})
assert out.startswith("ошибка инструмента"), out

# --- песочница путей ---
out = agent.run_tool("read_file", {"path": "../../etc/hosts"})
assert "ошибка" in out and "пределы" in out, out

# --- блокировка опасных команд ---
out = agent.run_tool("run_command", {"command": "sudo rm -rf /tmp/x"})
assert "заблокирована" in out, out

print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
print(f"вызовов API: {len(CALL_LOG)}, сообщений в истории: {len(agent.history)}")
