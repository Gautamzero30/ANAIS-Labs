"""A tiny tool-using agent that runs offline.

The agent follows the usual think -> act -> observe loop, but its "brain" is a
rule-based planner instead of a language model, so it needs no API key, no
network and no packages outside the standard library.

    python agent.py "what is (12 * 7) + 5"
    python agent.py "convert 10 km to miles"
    python agent.py "remember that the lab is due friday"
    python agent.py "what do you remember"
"""

import ast
import json
import operator
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

MEMORY_FILE = Path(__file__).with_name("memory.json")


# ---------------------------------------------------------------- tools

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
}


def _eval_node(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("only numbers and + - * / ** % are allowed")


def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression safely (no eval)."""
    result = _eval_node(ast.parse(expression, mode="eval").body)
    return str(round(result, 6))


_UNITS = {
    ("km", "miles"): 0.621371,
    ("miles", "km"): 1.609344,
    ("kg", "lb"): 2.204623,
    ("lb", "kg"): 0.453592,
    ("m", "ft"): 3.280840,
    ("ft", "m"): 0.304800,
}


def convert(value: str, src: str, dst: str) -> str:
    """Convert between a few common units."""
    if (src, dst) in (("c", "f"),):
        return f"{float(value) * 9 / 5 + 32:.2f} f"
    if (src, dst) in (("f", "c"),):
        return f"{(float(value) - 32) * 5 / 9:.2f} c"
    factor = _UNITS.get((src, dst))
    if factor is None:
        raise ValueError(f"I can't convert {src} to {dst}")
    return f"{float(value) * factor:.3f} {dst}"


def _load_memory() -> list:
    if MEMORY_FILE.exists():
        return json.loads(MEMORY_FILE.read_text())
    return []


def remember(fact: str) -> str:
    """Save a fact to a local JSON file."""
    facts = _load_memory()
    facts.append(fact)
    MEMORY_FILE.write_text(json.dumps(facts, indent=2))
    return f"saved ({len(facts)} facts in memory)"


def recall() -> str:
    """List the saved facts."""
    facts = _load_memory()
    return "; ".join(facts) if facts else "nothing yet"


def forget() -> str:
    """Delete every saved fact."""
    if MEMORY_FILE.exists():
        MEMORY_FILE.unlink()
    return "memory cleared"


def word_count(text: str) -> str:
    """Count the words in a piece of text."""
    return str(len(text.split()))


def average(numbers: str) -> str:
    """Average a list of numbers."""
    values = [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", numbers)]
    if not values:
        raise ValueError("no numbers to average")
    return str(round(sum(values) / len(values), 6))


def list_tools() -> str:
    """Name every tool with the first line of its docstring."""
    return "; ".join(f"{name}: {fn.__doc__.splitlines()[0]}" for name, fn in TOOLS.items())


TOOLS = {
    "calculator": calculator,
    "convert": convert,
    "remember": remember,
    "recall": recall,
    "forget": forget,
    "word_count": word_count,
    "average": average,
    "list_tools": list_tools,
}


# -------------------------------------------------------------- planner

@dataclass
class Step:
    thought: str
    tool: str | None = None
    args: tuple = ()


def plan(task: str) -> Step:
    """Pick a tool for the task. A real agent would ask an LLM here."""
    t = task.lower().strip()

    m = re.search(r"convert\s+([\d.]+)\s*(\w+)\s+to\s+(\w+)", t)
    if m:
        return Step("This is a unit conversion.", "convert", m.groups())

    m = re.search(r"([\d.]+)\s*%\s*of\s*([\d.]+)", t)
    if m:
        return Step("This is a percentage.", "calculator", (f"{m.group(1)} / 100 * {m.group(2)}",))

    m = re.search(r"remember(?: that)?\s+(.+)", task, re.IGNORECASE)
    if m:
        return Step("The user wants me to keep a fact.", "remember", (m.group(1),))

    if re.search(r"\bforget\b|clear (your )?memory", t):
        return Step("The user wants me to clear my memory.", "forget")

    if re.search(r"what do you (remember|know)|recall", t):
        return Step("The user asks what I have saved.", "recall")

    m = re.search(r"(?:average|mean) of\s+(.+)", t)
    if m:
        return Step("The user wants an average.", "average", (m.group(1),))

    if re.search(r"what can you do|\bhelp\b|list (your )?tools", t):
        return Step("The user asks which tools I have.", "list_tools")

    m = re.search(r"count the words in\s+(.+)", task, re.IGNORECASE)
    if m:
        return Step("This is a word count.", "word_count", (m.group(1),))

    expression = re.sub(r"^(what is|calculate|compute)\s+", "", t).rstrip("?")
    expression = expression.replace("plus", "+").replace("minus", "-")
    expression = expression.replace("times", "*").replace("divided by", "/")
    if re.fullmatch(r"[\d\s.+\-*/%()]+", expression):
        return Step("This looks like arithmetic.", "calculator", (expression,))

    return Step("No tool fits, so I answer directly.")


# ----------------------------------------------------------------- loop

@dataclass
class Agent:
    trace: list = field(default_factory=list)

    def run(self, task: str) -> str:
        """Run a task. "A then B" is split into steps that run in order."""
        answers = [self._run_one(part) for part in re.split(r"\s+(?:and then|then)\s+", task)]
        return " | ".join(answers)

    def _run_one(self, task: str) -> str:
        step = plan(task)
        self.trace.append(f"Thought: {step.thought}")
        if step.tool is None:
            answer = "Sorry, I don't have a tool for that yet."
        else:
            self.trace.append(f"Action: {step.tool}{step.args}")
            try:
                answer = TOOLS[step.tool](*step.args)
            except Exception as error:  # the agent reports tool errors instead of crashing
                answer = f"error: {error}"
            self.trace.append(f"Observation: {answer}")
        self.trace.append(f"Answer: {answer}")
        return answer


def chat() -> None:
    """Interactive mode: type tasks one by one, 'quit' to stop."""
    agent = Agent()
    while True:
        try:
            task = input("you> ").strip()
        except EOFError:
            break
        if task.lower() in ("quit", "exit"):
            break
        if task:
            print("agent>", agent.run(task))


def main() -> None:
    if sys.argv[1:] == ["-i"]:
        chat()
        return
    args = sys.argv[1:]
    as_json = "--json" in args
    task = " ".join(a for a in args if a != "--json") or "what is (12 * 7) + 5"
    agent = Agent()
    answer = agent.run(task)
    if as_json:
        print(json.dumps({"task": task, "answer": answer, "trace": agent.trace}, indent=2))
        return
    print(f"Task: {task}")
    print("\n".join(agent.trace))


if __name__ == "__main__":
    main()
