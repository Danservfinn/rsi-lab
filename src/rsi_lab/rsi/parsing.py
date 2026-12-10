"""Strict parsing of model completions.

Only the FIRST complete <answer>...</answer> block counts. A base model that
misses the stop token tends to keep writing new blocks; grading a later block
would reward invented continuations. extract_answer also returns the character
offset just past the first </answer> so the backend can cut completion tokens
there (in the loss too).
"""

from __future__ import annotations

import re

OPEN, CLOSE = "<answer>", "</answer>"
_FENCE = re.compile(r"```([A-Za-z]*)\s*\n(.*?)```", re.S)


class ParseError(ValueError):
    pass


def extract_answer(text: str) -> tuple[str, int]:
    start = text.find(OPEN)
    if start < 0:
        raise ParseError("no <answer>")
    end = text.find(CLOSE, start + len(OPEN))
    if end < 0:
        raise ParseError("unterminated <answer>")
    return text[start + len(OPEN):end].strip(), end + len(CLOSE)


def _fences(answer: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for lang, body in _FENCE.findall(answer):
        out.setdefault(lang.lower(), body.strip("\n"))
    return out


def parse_program_proposal(answer: str) -> tuple[str, str]:
    f = _fences(answer)
    prog, inp = f.get("python"), f.get("input")
    if not prog or inp is None:
        raise ParseError("proposal needs a ```python block and an ```input block")
    return prog.rstrip() + "\n", inp.strip()


def parse_induction_proposal(answer: str, n: int = 6) -> tuple[list[str], str]:
    f = _fences(answer)
    block = f.get("inputs")
    if block is None:
        raise ParseError("needs an ```inputs block")
    inputs = [ln.strip() for ln in block.splitlines() if ln.strip()]
    if len(inputs) != n:
        raise ParseError(f"needs exactly {n} inputs, got {len(inputs)}")
    m = re.search(r"Message:\s*(.+)", answer)
    if not m:
        raise ParseError("needs a 'Message:' line")
    return inputs, m.group(1).strip()[:200]


def parse_literal_answer(answer: str) -> str:
    s = answer.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[A-Za-z]*\s*\n?", "", s)
        s = re.sub(r"\n?```$", "", s)
    return s.strip()


def parse_program_answer(answer: str) -> str:
    f = _fences(answer)
    prog = f.get("python") or (answer.strip() if answer.strip().startswith(("def ", "import ", "from ", "class ")) else None)
    if not prog:
        raise ParseError("no program found")
    return prog.rstrip() + "\n"


def _prefilled(prefill: str, completion: str) -> tuple[str, int]:
    ans, end = extract_answer(prefill + completion)
    return ans, end - len(prefill)


def parse_prefilled_program_proposal(completion: str) -> tuple[tuple[str, str], int]:
    from rsi_lab.rsi.prompts import PROGRAM_PREFILL
    ans, cut = _prefilled(PROGRAM_PREFILL, completion)
    return parse_program_proposal(ans), cut


def parse_prefilled_induction_proposal(completion: str) -> tuple[tuple[list[str], str], int]:
    from rsi_lab.rsi.prompts import INDUCTION_PREFILL
    ans, cut = _prefilled(INDUCTION_PREFILL, completion)
    return parse_induction_proposal(ans), cut
