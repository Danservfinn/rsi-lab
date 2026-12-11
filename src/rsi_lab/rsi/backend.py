"""MLX backend: Qwen3.5 Base (4-bit) + LoRA, on-policy generation and REINFORCE updates.

Generation is adapted from mlx-lm-lora's generate_grpo (Apache-2.0, see NOTICE):
unique prompts share a prefilled prompt cache across their group, and sampling is
plain T=1 so rollouts are exactly on-policy. Differences: multiple stop
sequences (``</answer>`` tokenizes differently after ')', ']', quotes...), and
finish_reason is returned.

The loss is our own: hidden states are sliced to completion positions BEFORE the
tied output head, so full [B, W, 248K] logits are never materialized.
  L = sum_role w_role * sum_rows sum_tokens(-A * logp) / (N_role * norm_tokens)
N_role is the PLANNED row count, so filtering rows never rescales the objective.
The on-policy importance ratio is identically 1, so PPO clipping would be inert;
it is omitted.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from mlx_lm import load
from mlx_lm.generate import BatchGenerator
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx_lm_lora.recurrent_patch import enable_memory_safe_recurrences
from mlx_lm_lora.trainer.online_rl_utils import build_shared_prompt_cache, fork_prompt_cache
from mlx_lm_lora.trainer.sft_trainer import grad_checkpoint

from rsi_lab.rsi.backend_api import Rollout, TrainRow, plan_chunks

_CHECKPOINTED: set[type] = set()


def _checkpoint_layers_once(model) -> None:
    """grad_checkpoint patches the layer CLASS; patching twice would nest checkpoints."""
    cls = type(model.layers[0])
    if cls not in _CHECKPOINTED:
        grad_checkpoint(model.layers[0])
        _CHECKPOINTED.add(cls)


def answer_stop_sequences(tok, cache_path: Path | None = None) -> list[list[int]]:
    """Every token whose text ends with '</', followed by the tokens of 'answer>'."""
    if cache_path is not None and cache_path.exists():
        return json.loads(cache_path.read_text())
    tail = tok.encode("x</answer>", add_special_tokens=False)
    suffix = tail[-2:]  # 'answer', '>'
    assert tok.decode(suffix) == "answer>", tok.decode(suffix)
    vocab = getattr(tok, "vocab_size", None) or len(tok.get_vocab())
    seqs = [[i] + suffix for i in range(vocab) if tok.decode([i]).endswith("</")]
    if cache_path is not None:
        cache_path.write_text(json.dumps(seqs))
    return seqs


class MLXBackend:
    def __init__(self, model_path: str, *, lora_rank: int = 8, lora_scale: float = 4.0, lr: float = 2e-5,
                 grad_clip: float = 1.0, microbatch_tokens: int = 6000, norm_tokens: int = 640,
                 concurrency: int = 48, temperature: float = 1.0, seed: int = 0,
                 w_proposer: float = 1.0, w_solver: float = 1.0, grad_checkpointing: bool = True):
        mx.random.seed(seed)
        self.model_path = model_path
        self.model, self.tok = load(model_path)
        self.model.freeze()
        self.lora_config = {"rank": lora_rank, "scale": lora_scale, "dropout": 0.0}
        linear_to_lora_layers(self.model, -1, dict(self.lora_config))
        enable_memory_safe_recurrences()
        if grad_checkpointing:
            _checkpoint_layers_once(self.model)
        self.opt = optim.AdamW(learning_rate=lr, weight_decay=0.0)
        self.grad_clip = grad_clip
        self.microbatch_tokens = microbatch_tokens
        self.norm_tokens = norm_tokens
        self.concurrency = concurrency
        self.sampler = make_sampler(temp=temperature, top_p=1.0, min_p=0.0, top_k=0)
        self.role_weight = {"proposer": w_proposer, "solver": w_solver}
        self.eos = set(self.tok.eos_token_ids)
        self.stop_sequences = [[e] for e in sorted(self.eos)] + answer_stop_sequences(
            self.tok, Path(model_path) / "answer_stop_sequences.json")
        self._loss_and_grad = nn.value_and_grad(self.model, self._loss)

    # ------------------------------------------------------------------ helpers
    @property
    def _lm(self):
        return self.model.language_model

    def count_tokens(self, text: str) -> int:
        return len(self.tok.encode(text))

    def lora_parameter_names(self) -> list[str]:
        return [k for k, _ in tree_flatten(self.model.trainable_parameters())]

    # ------------------------------------------------------------------ generation
    def generate(self, prompts: list[str], group_size: int, max_tokens: int) -> list[list[Rollout]]:
        self.model.eval()
        ptoks = [self.tok.encode(p) for p in prompts]
        out: list[list[Rollout | None]] = [[None] * group_size for _ in prompts]
        for chunk in plan_chunks(len(prompts), group_size, self.concurrency):
            templates = ({i: build_shared_prompt_cache(self.model, ptoks[i]) for i, lo, hi in chunk if hi - lo > 1})
            gen_prompts, histories, caches, owners = [], [], [], []
            for i, lo, hi in chunk:
                for j in range(lo, hi):
                    cache = fork_prompt_cache(self.model, templates.get(i))
                    if cache is None:
                        gen_prompts.append(ptoks[i])
                        histories.append([])
                    else:
                        gen_prompts.append(ptoks[i][-1:])
                        histories.append(ptoks[i][:-1])
                    caches.append(cache)
                    owners.append((i, j))
            gen = BatchGenerator(self.model, stop_tokens=self.stop_sequences, sampler=self.sampler,
                                 completion_batch_size=len(gen_prompts), prefill_batch_size=len(gen_prompts))
            try:
                uids = gen.insert(gen_prompts, [max_tokens] * len(gen_prompts), caches=caches, all_tokens=histories)
                toks = {u: [] for u in uids}
                finish = {u: None for u in uids}
                while responses := gen.next_generated():
                    for r in responses:
                        toks[r.uid].append(r.token)
                        if getattr(r, "finish_reason", None):
                            finish[r.uid] = r.finish_reason
            finally:
                gen.close()
            for u, (i, j) in zip(uids, owners):
                ids = toks[u]
                text_ids = ids[:-1] if ids and ids[-1] in self.eos else ids
                out[i][j] = Rollout(prompt_index=i, text=self.tok.decode(text_ids), n_tokens=len(ids),
                                    finish_reason=finish[u] or "length", tokens=ids)
            # Free each chunk's KV caches before the next: they otherwise accumulate across chunks.
            del templates, caches, gen
            mx.clear_cache()
        # Release generation caches before anything else runs: a 4B update right after a 64-way generation,
        # with ~11 GB of cached buffers still held, paged the GPU until macOS killed the command buffer
        # ("Impacting Interactivity"), measured 2026-12-10.
        mx.clear_cache()
        return out  # type: ignore[return-value]

    # ------------------------------------------------------------------ training
    def _cut(self, ids: list[int], cut_chars: int | None) -> list[int]:
        """Keep sampled tokens through the first '</answer>' (cut_chars is a text offset)."""
        if cut_chars is None:
            return ids
        lo, hi = 1, len(ids)
        while lo < hi:
            mid = (lo + hi) // 2
            if len(self.tok.decode(ids[:mid])) >= cut_chars:
                hi = mid
            else:
                lo = mid + 1
        return ids[:lo]

    def _loss(self, inputs, flat_idx, targets, coef):
        lm = self._lm
        h = lm.model(inputs)                                  # [B, W, D]
        h = mx.take(h.reshape(-1, h.shape[-1]), flat_idx, axis=0)  # [N, D] completion positions only
        if lm.args.tie_word_embeddings:
            logits = lm.model.embed_tokens.as_linear(h)
        else:
            logits = lm.lm_head(h)
        logits = logits.astype(mx.float32)
        logp = mx.take_along_axis(logits, targets[:, None], axis=-1).squeeze(-1) - mx.logsumexp(logits, axis=-1)
        return (coef * logp).sum()

    def _microbatches(self, rows):
        """Group by role, sort by length, pack under a padded-token budget."""
        batches = []
        for role in ("proposer", "solver"):
            mine = sorted((r for r in rows if r[0] == role), key=lambda r: len(r[1]) + len(r[2]))
            cur, width = [], 0
            for r in mine:
                w = max(width, len(r[1]) + len(r[2]))
                if cur and w * (len(cur) + 1) > self.microbatch_tokens:
                    batches.append(cur)
                    cur, w = [], len(r[1]) + len(r[2])
                cur.append(r)
                width = w
            if cur:
                batches.append(cur)
        return batches

    def update(self, rows: list[TrainRow], planned_rows: dict[str, int]) -> dict:
        t0 = time.time()
        self.model.train()  # the eval-mode DeltaNet kernel has no backward pass
        prepared = []
        for r in rows:
            p_ids = self.tok.encode(r.prompt)
            c_ids = self._cut(list(r.rollout.tokens), r.cut_chars)
            if not c_ids:
                continue
            scale = self.role_weight[r.role] / (max(1, planned_rows.get(r.role, 1)) * self.norm_tokens)
            prepared.append((r.role, p_ids, c_ids, -r.advantage * scale))
        if not prepared:
            return {"rows": 0}
        grads, total_loss, n_tok = None, 0.0, 0
        for mb in self._microbatches(prepared):
            width = max(len(p) + len(c) for _, p, c, _ in mb)
            inputs = np.zeros((len(mb), width - 1), dtype=np.int32)
            flat, targets, coef = [], [], []
            for b, (_, p, c, k) in enumerate(mb):
                seq = p + c
                inputs[b, : len(seq) - 1] = seq[:-1]
                for t in range(len(p) - 1, len(seq) - 1):  # position t predicts token t+1 (a completion token)
                    flat.append(b * (width - 1) + t)
                    targets.append(seq[t + 1])
                    coef.append(k)
            loss, g = self._loss_and_grad(mx.array(inputs), mx.array(np.array(flat, dtype=np.int32)),
                                          mx.array(np.array(targets, dtype=np.int32)),
                                          mx.array(np.array(coef, dtype=np.float32)))
            grads = g if grads is None else tree_map(lambda a, b: a + b, grads, g)
            mx.eval(loss, grads)
            total_loss += loss.item()
            n_tok += len(flat)
        grads, norm = optim.clip_grad_norm(grads, self.grad_clip)
        norm_v = float(norm.item())
        if not np.isfinite(norm_v):
            raise FloatingPointError("non-finite gradient; update aborted")
        self.opt.update(self.model, grads)
        mx.eval(self.model.trainable_parameters(), self.opt.state)
        del grads
        mx.clear_cache()
        roles = {role: sum(1 for x in prepared if x[0] == role) for role in ("proposer", "solver")}
        return {"loss": total_loss, "grad_norm": norm_v, "rows": len(prepared), "tokens": n_tok,
                "rows_proposer": roles["proposer"], "rows_solver": roles["solver"], "seconds": time.time() - t0,
                "peak_memory_gb": mx.get_peak_memory() / 2**30}

    # ------------------------------------------------------------------ checkpoints
    def save(self, path: str) -> str:
        d = Path(path)
        d.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(str(d / "adapters.safetensors"), dict(tree_flatten(self.model.trainable_parameters())))
        mx.save_safetensors(str(d / "optimizer.safetensors"), dict(tree_flatten(self.opt.state)))
        # MLX 0.32 does not allow assigning mx.random.state, so draw a seed now and reseed from it on
        # both save and load: the continuation after a reload is then identical.
        rng_seed = int(mx.random.randint(0, 2**31 - 1, ()).item())
        mx.random.seed(rng_seed)
        (d / "lora_config.json").write_text(json.dumps({**self.lora_config, "model_path": self.model_path}))
        (d / "rng.json").write_text(json.dumps({"seed": rng_seed}))
        h = hashlib.sha256()
        for name in ("adapters.safetensors", "optimizer.safetensors", "lora_config.json"):
            h.update((d / name).read_bytes())
        return h.hexdigest()

    def load(self, path: str) -> None:
        d = Path(path)
        weights = mx.load(str(d / "adapters.safetensors"))
        expected = set(self.lora_parameter_names())
        if set(weights) != expected:
            raise ValueError(f"adapter keys mismatch: {len(set(weights) ^ expected)} differ")
        self.model.load_weights(list(weights.items()), strict=False)
        self.opt.state = tree_unflatten(list(mx.load(str(d / "optimizer.safetensors")).items()))
        mx.random.seed(json.loads((d / "rng.json").read_text())["seed"])
        mx.eval(self.model.trainable_parameters(), self.opt.state)
