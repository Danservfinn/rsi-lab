"""Base-model prompts (our own wording; fixes AZR's swapped difficulty criteria).

These strings are part of the sealed protocol: changing them after sealing
requires a deviation record. Worked examples and SEED_TASKS are format
examples, declared in the pre-registration, not training labels.
"""

from __future__ import annotations

from rsi_lab.tasks.model import InductionTask, ProgramTask

RULES = (
    "Rules: deterministic code only; at most 30 lines; the entry point is `def f(...)` (helpers and classes allowed); "
    "allowed imports: math, itertools, functools, collections, heapq, bisect, string, re, operator, fractions, copy; "
    "no randomness, files, printing, or names starting with an underscore; f returns only int, float, str, bool, "
    "None, list, tuple, dict or set values. The input is the argument list exactly as written inside f(...), "
    "using literals only."
)

# Hand-written seed tasks (format examples for the proposer; declared in prereg).
SEED_TASKS = [
    ("def f(s):\n    return s[::-1].upper()\n", "'abc'"),
    ("def f(xs):\n    return sorted(set(xs), reverse=True)\n", "[3, 1, 3, 2]"),
    ("def f(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n", "10"),
    ("def f(words):\n    counts = {}\n    for w in words:\n        counts[w[0]] = counts.get(w[0], 0) + 1\n    return counts\n",
     "['apple', 'avocado', 'banana']"),
    ("def f(a, b):\n    return [x * y for x, y in zip(a, b) if x > y]\n", "[3, 1, 4], [2, 2, 1]"),
    ("def f(text, k):\n    out = []\n    for ch in text:\n        out.append(chr((ord(ch) - 97 + k) % 26 + 97))\n    return ''.join(out)\n",
     "'xyz', 2"),
    ("def f(grid):\n    return [sum(row) for row in zip(*grid)]\n", "[[1, 2], [3, 4], [5, 6]]"),
    ("def f(n):\n    steps = 0\n    while n != 1:\n        n = n // 2 if n % 2 == 0 else 3 * n + 1\n        steps += 1\n    return steps\n",
     "6"),
]


# Proposer outputs are prefilled with the opening of the answer. Measured on the 4B base model
# (2026-12-10): without it 0/32 proposals were valid (78% ran out of tokens while "reasoning");
# with it 8/32 were valid, 12% truncated, mean 140 tokens.
PROGRAM_PREFILL = "<answer>\n```python\n"
INDUCTION_PREFILL = "<answer>\n```inputs\n"


def _block(program: str) -> str:
    return "```python\n" + program.rstrip() + "\n```"


def program_proposal_prompt(refs: list[ProgramTask]) -> str:
    ex = "\n\n".join(f"Example {i + 1}:\n{_block(t.program)}\nInput: {t.input_text}\nOutput: {t.output_repr}"
                     for i, t in enumerate(refs))
    return (
        "You design short Python puzzles. Write a NEW function f and one input. A good puzzle takes several "
        "careful reasoning steps to trace: a reader should be able to work out the output from the input, "
        "and to find an input that gives the output, but neither should be obvious.\n"
        f"{RULES}\nYour puzzle must be clearly different from these examples:\n\n{ex}\n\n"
        "Answer in exactly this format, with no explanation:\n"
        "<answer>\n```python\ndef f(...):\n    ...\n```\n```input\n...\n```\n</answer>\n\n" + PROGRAM_PREFILL
    )


def induction_proposal_prompt(task: ProgramTask) -> str:
    return (
        "Below is a Python function. Write 6 different inputs that together reveal what it does, including "
        "edge cases, and a one-line message that hints at its behavior without giving the code.\n"
        "Each input is the argument list exactly as written inside f(...), one per line, literals only.\n\n"
        f"{_block(task.program)}\n\n"
        "Answer in exactly this format, with no explanation:\n<answer>\n```inputs\n...\n...\n...\n...\n...\n...\n```\n"
        "Message: ...\n</answer>\n\n" + INDUCTION_PREFILL
    )


_DED_EXAMPLE = ("```python\ndef f(s):\n    return s[::-1].upper()\n```\nCall: f('abc')\n"
                "<think>Reversed is 'cba'; upper-case gives 'CBA'.</think>\n<answer>'CBA'</answer>")
_ABD_EXAMPLE = ("```python\ndef f(s):\n    return s[::-1].upper()\n```\nOutput: 'CBA'\n"
                "<think>The output is the reversed, upper-cased input, so 'abc' works.</think>\n<answer>'abc'</answer>")
_IND_EXAMPLE = ("f('abc') == 'CBA'\nf('x') == 'X'\nf('') == ''\nMessage: reverses and capitalizes\n"
                "<think>Reverse the string, then upper-case it.</think>\n"
                "<answer>\n```python\ndef f(s):\n    return s[::-1].upper()\n```\n</answer>")


def deduction_prompt(task: ProgramTask) -> str:
    return (
        "Predict the exact return value of the function call. Think step by step, briefly, inside <think></think>, then "
        "give the value as a Python literal inside <answer></answer>.\n\n"
        f"Example:\n{_DED_EXAMPLE}\n\nNow:\n{_block(task.program)}\nCall: f({task.input_text})\n<think>\n"
    )


def abduction_prompt(task: ProgramTask) -> str:
    return (
        "Find an input for which the function returns the given output. Think briefly inside <think></think>, then give the "
        "arguments exactly as written inside f(...), as Python literals, inside <answer></answer>.\n\n"
        f"Example:\n{_ABD_EXAMPLE}\n\nNow:\n{_block(task.program)}\nOutput: {task.output_repr}\n<think>\n"
    )


def induction_prompt(task: InductionTask) -> str:
    pairs = "\n".join(f"f({i}) == {o}" for i, o in task.visible)
    return (
        "Write a Python function f that matches the examples; hidden tests will check more inputs. "
        f"{RULES}\nThink briefly inside <think></think>, then give the code inside <answer></answer>.\n\n"
        f"Example:\n{_IND_EXAMPLE}\n\nNow:\n{pairs}\nMessage: {task.message}\n<think>\n"
    )


def optimize_prompt(task: ProgramTask | InductionTask) -> str:
    """v1 optimize mode (idea from SelfForge-35B: reward = same outputs, measurably faster)."""
    return (
        "Rewrite the function below so it returns exactly the same value for every input but runs much faster. "
        "Hidden tests compare the outputs on new inputs and time both versions, setup code included. "
        f"{RULES}\nThink briefly inside <think></think>, then give the complete new code inside <answer></answer>.\n\n"
        f"Now:\n{_block(task.program)}\n<think>\n"
    )
