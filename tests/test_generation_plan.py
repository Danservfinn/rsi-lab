"""Generation chunking and resumable evals (the 4B n=64 eval ran out of GPU memory on 2026-12-10)."""

import json

from rsi_lab.evals.runner import evaluate_problems
from rsi_lab.evals.suites.common import EvalProblem
from rsi_lab.rsi.backend_api import plan_chunks
from rsi_lab.rsi.fake_backend import FakeBackend
from rsi_lab.tasks.literals import canon_str


def _flat(chunks):
    return [(i, j) for c in chunks for (i, lo, hi) in c for j in range(lo, hi)]


def test_chunks_never_exceed_concurrency_when_group_is_larger():
    chunks = plan_chunks(n_prompts=3, group_size=64, concurrency=32)
    assert all(sum(hi - lo for _, lo, hi in c) <= 32 for c in chunks)
    assert _flat(chunks) == [(i, j) for i in range(3) for j in range(64)]


def test_small_groups_pack_whole_prompts_per_chunk():
    chunks = plan_chunks(n_prompts=10, group_size=4, concurrency=32)
    assert [len(c) for c in chunks] == [8, 2]
    assert all(lo == 0 and hi == 4 for c in chunks for _, lo, hi in c)


def test_uneven_split_covers_every_sample_once():
    chunks = plan_chunks(n_prompts=2, group_size=50, concurrency=32)
    assert _flat(chunks) == [(i, j) for i in range(2) for j in range(50)]
    assert all(sum(hi - lo for _, lo, hi in c) <= 32 for c in chunks)


def _problems(k):
    return [EvalProblem(pid=f"p{i}", kind="cruxeval-O", program=f"def f(n):\n    return n + {i}\n",
                        input_text="3", output_repr=repr(3 + i), gold_canon=canon_str(3 + i))
            for i in range(k)]


class CountingBackend(FakeBackend):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.prompts_seen = 0

    def generate(self, prompts, group_size, max_tokens):
        self.prompts_seen += len(prompts)
        return super().generate(prompts, group_size, max_tokens)


def test_eval_writes_progress_and_resumes_without_regenerating(tmp_path):
    probs = _problems(5)
    prog = tmp_path / "progress.jsonl"
    b1 = CountingBackend(seed=1, skill=0.9)
    counts1, _ = evaluate_problems(b1, None, probs[:3], 4, 64, block=2, progress_path=prog)
    lines = [json.loads(x) for x in prog.read_text().splitlines()]
    assert [x["pid"] for x in lines] == ["p0", "p1", "p2"]
    b2 = CountingBackend(seed=2, skill=0.9)
    counts2, _ = evaluate_problems(b2, None, probs, 4, 64, block=2, progress_path=prog)
    assert b2.prompts_seen == 2                     # only p3, p4 generated
    assert {k: counts2[k] for k in counts1} == counts1
    assert set(counts2) == {p.pid for p in probs}


def test_progress_from_a_different_n_is_rejected(tmp_path):
    prog = tmp_path / "progress.jsonl"
    evaluate_problems(FakeBackend(seed=1), None, _problems(2), 4, 64, progress_path=prog)
    try:
        evaluate_problems(FakeBackend(seed=1), None, _problems(2), 8, 64, progress_path=prog)
    except ValueError as e:
        assert "n=4" in str(e)
    else:
        raise AssertionError("expected ValueError")
