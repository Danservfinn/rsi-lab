"""Real-model tests on Qwen3.5-0.8B-Base (4-bit). Opt in with RSI_LAB_MLX=1."""

import os
from pathlib import Path

import pytest

pytestmark = [pytest.mark.mlx, pytest.mark.skipif(os.environ.get("RSI_LAB_MLX") != "1",
                                                   reason="set RSI_LAB_MLX=1 to run MLX model tests")]
MODEL = str(Path(__file__).resolve().parents[1] / "models" / "qwen3.5-0.8b-base-4bit")


@pytest.fixture(scope="module")
def backend():
    from rsi_lab.rsi.backend import MLXBackend
    return MLXBackend(MODEL, concurrency=8, microbatch_tokens=3000, seed=0)


def test_lora_covers_both_attention_types_and_mlp(backend):
    names = backend.lora_parameter_names()
    assert any("linear_attn.in_proj_qkv.lora_a" in n for n in names)
    assert any("self_attn.q_proj.lora_a" in n for n in names)
    assert any("mlp.down_proj.lora_b" in n for n in names)


def test_stop_sequences_cover_merged_closing_tags(backend):
    tok = backend.tok
    seqs = {tuple(s) for s in backend.stop_sequences}
    for text in ["1</answer>", ")</answer>", "']</answer>"[1:], "'abc'</answer>"]:
        ids = tok.encode(text, add_special_tokens=False)
        assert any(tuple(ids[-len(s):]) == s for s in seqs), text


def test_generate_returns_groups_with_finish_reasons(backend):
    out = backend.generate(["The capital of France is", "def add(a, b):\n    return"], group_size=2, max_tokens=12)
    assert [len(g) for g in out] == [2, 2]
    for g in out:
        for r in g:
            assert r.finish_reason in ("stop", "length") and len(r.tokens) == r.n_tokens >= 1


def _rows(backend):
    from rsi_lab.rsi.backend_api import TrainRow
    out = backend.generate(["Predict: f(2) where f(x)=x*3. <answer>"], group_size=4, max_tokens=8)
    return [TrainRow("Predict: f(2) where f(x)=x*3. <answer>", r, adv, "solver", None)
            for r, adv in zip(out[0], [0.1, -1.0, 0.1, -1.0])]


def _snapshot(backend):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    return {k: mx.array(v) for k, v in tree_flatten(backend.model.trainable_parameters())}


def test_update_changes_lora_weights_with_finite_loss(backend):
    import mlx.core as mx
    before = _snapshot(backend)
    m = backend.update(_rows(backend), {"solver": 4})
    after = _snapshot(backend)
    assert m["rows"] == 4 and m["tokens"] > 0
    assert m["grad_norm"] > 0 and m["loss"] == m["loss"]
    assert any(not mx.array_equal(before[k], after[k]).item() for k in before)


def test_checkpoint_restores_state_exactly_and_sampling_resumes_identically(backend, tmp_path):
    """MLX's backward pass on this model is not bit-deterministic (gradient norms vary ~0.3% on identical
    inputs, see docs/DESIGN.md), so we require exact restoration of weights, optimizer state and the
    sampling stream rather than a bit-identical next update."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    rows = _rows(backend)
    backend.update(rows, {"solver": 4})
    w0, o0 = _snapshot(backend), {k: mx.array(v) for k, v in tree_flatten(backend.opt.state)}
    backend.save(str(tmp_path / "ck"))
    gen_a = backend.generate(["Once upon a time"], group_size=2, max_tokens=10)
    backend.update(rows, {"solver": 4})
    backend.load(str(tmp_path / "ck"))
    w1, o1 = _snapshot(backend), {k: mx.array(v) for k, v in tree_flatten(backend.opt.state)}
    assert all(mx.array_equal(w0[k], w1[k]).item() for k in w0)
    assert set(o0) == set(o1) and all(mx.array_equal(o0[k], o1[k]).item() for k in o0)
    gen_b = backend.generate(["Once upon a time"], group_size=2, max_tokens=10)
    assert [r.tokens for r in gen_a[0]] == [r.tokens for r in gen_b[0]]
