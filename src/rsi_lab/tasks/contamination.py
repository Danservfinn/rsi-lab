"""Contamination guard: keep proposed training tasks disjoint from eval problems.

Flags exact structural copies (normalized-AST hash), near copies (MinHash over
normalized 5-token shingles, Jaccard >= 0.7) and reuse of an eval (input,
output) pair. Collisions are DROPPED from the update and logged, never scored,
so the proposer gets no gradient shaped by the eval set.
"""

from __future__ import annotations

import io
import keyword
import builtins
import tokenize
from dataclasses import dataclass

from datasketch import MinHash, MinHashLSH

from rsi_lab.tasks.literals import LiteralError, canon_str, parse_args_text, safe_literal
from rsi_lab.tasks.signatures import ast_hash

NUM_PERM = 128
THRESHOLD = 0.7
_KEEP = set(keyword.kwlist) | set(dir(builtins))


def shingles(program: str, n: int = 5) -> set[str]:
    toks = []
    try:
        for t in tokenize.generate_tokens(io.StringIO(program).readline):
            if t.type == tokenize.NAME:
                toks.append(t.string if t.string in _KEEP else "ID")
            elif t.type == tokenize.NUMBER:
                toks.append("NUM")
            elif t.type == tokenize.STRING:
                toks.append("STR")
            elif t.type == tokenize.OP:
                toks.append(t.string)
            elif t.type == tokenize.INDENT:
                toks.append("IND")
            elif t.type == tokenize.DEDENT:
                toks.append("DED")
    except (tokenize.TokenError, IndentationError, SyntaxError):
        toks = program.split()
    if len(toks) < n:
        return {" ".join(toks)}
    return {" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def _minhash(sh: set[str]) -> MinHash:
    m = MinHash(num_perm=NUM_PERM)
    for s in sh:
        m.update(s.encode())
    return m


@dataclass
class Collision:
    kind: str  # ast_hash | minhash | io_pair
    eval_id: str
    similarity: float


class EvalIndex:
    def __init__(self):
        self.ast_hashes: dict[str, str] = {}
        self.lsh = MinHashLSH(threshold=THRESHOLD, num_perm=NUM_PERM)
        self.shingles: dict[str, set[str]] = {}
        self.io_pairs: dict[tuple[str, str], str] = {}

    @classmethod
    def build(cls, problems: list[tuple[str, str, str]], ids: list[str] | None = None) -> "EvalIndex":
        """problems: (program, input_text, output_text)."""
        idx = cls()
        for k, (program, inp, out) in enumerate(problems):
            pid = ids[k] if ids else f"eval_{k}"
            idx.ast_hashes.setdefault(ast_hash(program), pid)
            sh = shingles(program)
            idx.shingles[pid] = sh
            idx.lsh.insert(pid, _minhash(sh))
            try:
                idx.io_pairs[(canon_str(parse_args_text(inp)), canon_str(safe_literal(out)))] = pid
            except LiteralError:
                pass
        return idx

    def nearest_similarity(self, program: str) -> float:
        sh = shingles(program)
        best = 0.0
        for pid in self.lsh.query(_minhash(sh)):
            other = self.shingles[pid]
            best = max(best, len(sh & other) / max(1, len(sh | other)))
        return best

    def check(self, program: str, input_canon: str | None, output_canon: str | None) -> Collision | None:
        h = ast_hash(program)
        if h in self.ast_hashes:
            return Collision("ast_hash", self.ast_hashes[h], 1.0)
        sh = shingles(program)
        for pid in self.lsh.query(_minhash(sh)):
            other = self.shingles[pid]
            sim = len(sh & other) / max(1, len(sh | other))
            if sim >= THRESHOLD:
                return Collision("minhash", pid, sim)
        if input_canon is not None and (input_canon, output_canon) in self.io_pairs:
            return Collision("io_pair", self.io_pairs[(input_canon, output_canon)], 1.0)
        return None
