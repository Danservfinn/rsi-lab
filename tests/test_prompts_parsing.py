import pytest

from rsi_lab.rsi import prompts
from rsi_lab.rsi.parsing import (ParseError, extract_answer, parse_induction_proposal, parse_literal_answer,
                                 parse_program_answer, parse_program_proposal)
from rsi_lab.tasks.model import InductionTask, ProgramTask


def test_extract_first_complete_answer_and_offset():
    text = "<think>hmm</think>\n<answer>[1, 2]</answer>\n<answer>999</answer>"
    ans, end = extract_answer(text)
    assert ans == "[1, 2]"
    assert text[:end].endswith("</answer>") and "999" not in text[:end]


@pytest.mark.parametrize("text", ["no tags here", "<answer>unterminated", "</answer><answer>"])
def test_extract_answer_errors(text):
    with pytest.raises(ParseError):
        extract_answer(text)


def test_parse_program_proposal():
    ans = "```python\ndef f(xs):\n    return sorted(xs)\n```\n```input\n[3, 1, 2]\n```"
    prog, inp = parse_program_proposal(ans)
    assert prog.startswith("def f(xs):") and inp == "[3, 1, 2]"
    with pytest.raises(ParseError):
        parse_program_proposal("```python\ndef f(x): return x\n```")


def test_parse_induction_proposal():
    ans = "```inputs\n[1, 2]\n[3]\n[]\n[5, 5]\n[0]\n[9, 1]\n```\nMessage: sorts the list"
    inputs, msg = parse_induction_proposal(ans)
    assert len(inputs) == 6 and inputs[2] == "[]" and msg == "sorts the list"
    with pytest.raises(ParseError):
        parse_induction_proposal("```inputs\n[1]\n```\nMessage: too few")


def test_parse_literal_and_program_answers():
    assert parse_literal_answer(" ```\n[1, 2]\n``` ") == "[1, 2]"
    assert parse_literal_answer("'CBA'") == "'CBA'"
    assert parse_program_answer("```python\ndef f(x):\n    return x\n```").startswith("def f")
    assert parse_program_answer("def f(x):\n    return x").startswith("def f")


def _task():
    return ProgramTask(program="def f(s):\n    return s[::-1]\n", input_text="'abc'", output_repr="'cba'",
                       output_canon='["s","cba"]', input_canon='["t",[["s","abc"]]]', signature="x", ast_hash="h", step=0)


def test_solver_prompts_contain_task_and_end_ready_to_think():
    t = _task()
    ded = prompts.deduction_prompt(t)
    abd = prompts.abduction_prompt(t)
    assert "f('abc')" in ded and "'cba'" not in ded.split("Now:")[1]
    assert "'cba'" in abd.split("Now:")[1] and "'abc'" not in abd.split("Now:")[1]
    for p in (ded, abd):
        assert p.endswith("<think>\n")


def test_induction_prompt_hides_hidden_pairs():
    it = InductionTask(program="def f(x):\n    return x * 2\n", inputs=["1", "2", "3", "4", "5", "6"],
                       output_reprs=["2", "4", "6", "8", "10", "12"], output_canons=[""] * 6, message="doubles", step=0)
    p = prompts.induction_prompt(it)
    now = p.split("Now:")[1]
    assert "f(1) == 2" in now and "f(4)" not in now and "return x * 2" not in now


def test_proposer_prompt_lists_references_and_rules():
    p = prompts.program_proposal_prompt([_task(), _task()])
    assert p.count("```python") >= 2 and "underscore" in p and p.endswith(prompts.PROGRAM_PREFILL)
    q = prompts.induction_proposal_prompt(_task())
    assert q.endswith(prompts.INDUCTION_PREFILL)


def test_prefilled_proposals_parse_with_prefill_restored():
    from rsi_lab.rsi.parsing import parse_prefilled_program_proposal
    completion = "def f(x):\n    return x\n```\n```input\n3\n```\n</answer>"
    (prog, inp), cut = parse_prefilled_program_proposal(completion)
    assert prog.startswith("def f") and inp == "3" and completion[:cut].endswith("</answer>")


def test_seed_tasks_are_declared():
    assert len(prompts.SEED_TASKS) >= 8
