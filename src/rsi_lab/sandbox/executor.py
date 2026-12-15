"""Parent-side sandbox executor: one untrusted job per sandboxed process.

Process launch and kill pattern follows ShinkaEvolve's launch/local.py
(new session + killpg). The parent never trusts a verdict from the sandbox: it
only accepts reprs from a nonce-tagged result line and compares values itself
(see rsi_lab.tasks.literals).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import secrets
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from . import runner as runner_mod
from .footprint import memory_pressure_level, phys_footprint
from .profile import PROFILE_TEMPLATE, build_profile

SANDBOX_EXEC = "/usr/bin/sandbox-exec"
RUNNER_SOURCE = Path(runner_mod.__file__).read_text()
MAX_STDOUT = 64 * 1024
MAX_STDERR = 8 * 1024
PRESSURE_CRITICAL = 4

PROBE_PROGRAM = "def f(a, b):\n    return sorted([a, b])[0] * 2\n"
PROBE_INPUT = "3, 5"
PROBE_REPR = "6"


class SandboxEnvironmentError(RuntimeError):
    """The sandbox itself is broken. Never scored as a model failure."""


@dataclass
class Job:
    program: str
    inputs: list[str]
    per_call_cpu: float = 0.25
    policy: str = "task"  # task | eval | trusted (dataset code only)
    hash_seed: int | None = None
    entry: str = "f"
    max_input_chars: int = 500  # only honored for policy eval/trusted (dataset inputs)
    timing: bool = False  # report CPU seconds for module execution + calls (optimize mode)


@dataclass
class CallResult:
    status: str  # ok | error | bad_input | bad_output | timeout
    repr: str | None = None
    error: str | None = None


@dataclass
class JobResult:
    status: str  # ok | policy | timeout | memory | crash | protocol | pressure
    results: list[CallResult] = field(default_factory=list)
    policy_error: str | None = None
    detail: str = ""
    exit_code: int | None = None
    seed: int | None = None
    wall_s: float = 0.0
    peak_mb: float = 0.0
    cpu_s: float | None = None  # only for Job(timing=True); measured by the trusted runner


def default_python() -> str:
    return os.path.realpath(getattr(sys, "_base_executable", sys.executable))


def stdlib_for(python: str) -> str:
    prefix = Path(python).resolve().parent.parent if Path(python).exists() else Path(python).parent.parent
    return str(prefix / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}")


class _Watchdog:
    """One thread polls every live job's physical footprint and global memory pressure."""

    def __init__(self, limit_bytes: int, interval: float = 0.02):
        self.limit = limit_bytes
        self.interval = interval
        self.jobs: dict[int, dict] = {}
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None

    def add(self, pid: int) -> dict:
        state = {"memory": False, "pressure": False, "peak": 0}
        with self.lock:
            self.jobs[pid] = state
            if self.thread is None or not self.thread.is_alive():
                self.thread = threading.Thread(target=self._loop, daemon=True)
                self.thread.start()
        return state

    def remove(self, pid: int) -> None:
        with self.lock:
            self.jobs.pop(pid, None)

    def _loop(self) -> None:
        tick = 0
        while True:
            with self.lock:
                items = list(self.jobs.items())
            if not items:
                time.sleep(self.interval)
                continue
            critical = tick % 12 == 0 and memory_pressure_level() >= PRESSURE_CRITICAL
            for pid, state in items:
                fp = phys_footprint(pid)
                if fp is None:
                    continue
                state["peak"] = max(state["peak"], fp)
                if fp > self.limit or critical:
                    state["memory" if fp > self.limit else "pressure"] = True
                    _killpg(pid)
            tick += 1
            time.sleep(self.interval)


def _killpg(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _read_capped(stream, cap: int, sink: list) -> None:
    data = stream.read(cap + 1)
    sink.append(data)
    stream.close()


class Executor:
    def __init__(self, python: str | None = None, workers: int = 6, footprint_limit_mb: int = 512,
                 wall_base_s: float = 3.0, wall_factor: float = 4.0):
        self.python = python or default_python()
        self.stdlib = stdlib_for(self.python)
        self.profile = build_profile(self.python, self.stdlib)
        self.workers = workers
        self.wall_base_s = wall_base_s
        self.wall_factor = wall_factor
        self.watchdog = _Watchdog(footprint_limit_mb * 1024 * 1024)
        self.executor_hash = self._hash()

    # ------------------------------------------------------------------ identity
    def _hash(self) -> str:
        h = hashlib.sha256()
        h.update(RUNNER_SOURCE.encode())
        h.update(PROFILE_TEMPLATE.encode())
        try:
            h.update(Path(self.python).read_bytes())
        except OSError:
            h.update(b"missing-interpreter:" + self.python.encode())
        h.update(sys.version.encode())
        h.update(platform.mac_ver()[0].encode())
        try:
            build = subprocess.run(["/usr/bin/sw_vers", "-buildVersion"], capture_output=True, text=True).stdout
        except OSError:
            build = ""
        h.update(build.strip().encode())
        return h.hexdigest()

    # ------------------------------------------------------------------ running
    def selftest(self) -> None:
        res = self.run(Job(program=PROBE_PROGRAM, inputs=[PROBE_INPUT]))
        ok = res.status == "ok" and res.results and res.results[0].repr == PROBE_REPR
        if not ok:
            raise SandboxEnvironmentError(f"probe failed: status={res.status} detail={res.detail!r}")

    def run_many(self, jobs: list[Job]) -> list[JobResult]:
        if not jobs:
            return []
        with ThreadPoolExecutor(max_workers=min(self.workers, len(jobs))) as pool:
            return list(pool.map(self.run, jobs))

    def run(self, job: Job) -> JobResult:
        seed = job.hash_seed if job.hash_seed is not None else secrets.randbelow(2**32)
        n = max(1, len(job.inputs))
        nonce = secrets.token_hex(16)
        cpu_cap = max(1, math.ceil(job.per_call_cpu * (n + 1)))
        payload = json.dumps({
            "nonce": nonce, "program": job.program, "inputs": list(job.inputs), "policy": job.policy,
            "per_call_cpu": job.per_call_cpu, "cpu_cap_s": cpu_cap, "entry": job.entry,
            "max_input_chars": job.max_input_chars, "timing": job.timing,
        }).encode()
        wall = self.wall_base_s + job.per_call_cpu * (n + 1) * self.wall_factor
        argv = [SANDBOX_EXEC, "-p", self.profile, self.python, "-S", "-P", "-B", "-c", RUNNER_SOURCE]
        env = {"PYTHONHASHSEED": str(seed), "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
        t0 = time.monotonic()
        try:
            proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    env=env, cwd="/", start_new_session=True, close_fds=True)
        except OSError as e:
            return JobResult(status="crash", detail=f"spawn failed: {e}", seed=seed)
        state = self.watchdog.add(proc.pid)
        out, err = [], []
        readers = [threading.Thread(target=_read_capped, args=(proc.stdout, MAX_STDOUT, out), daemon=True),
                   threading.Thread(target=_read_capped, args=(proc.stderr, MAX_STDERR, err), daemon=True)]
        for t in readers:
            t.start()
        try:
            proc.stdin.write(payload)
            proc.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        wall_hit = False
        try:
            proc.wait(timeout=wall)
        except subprocess.TimeoutExpired:
            wall_hit = True
            _killpg(proc.pid)
            proc.wait()
        for t in readers:
            t.join(timeout=5)
        self.watchdog.remove(proc.pid)
        elapsed = time.monotonic() - t0
        stdout = out[0] if out else b""
        stderr = (err[0] if err else b"")[:MAX_STDERR].decode("utf-8", "replace")
        rc = proc.returncode
        base = dict(exit_code=rc, seed=seed, wall_s=elapsed, peak_mb=state["peak"] / 2**20)

        if state["memory"]:
            return JobResult(status="memory", detail="footprint limit exceeded", **base)
        if state["pressure"]:
            return JobResult(status="pressure", detail="system memory pressure critical", **base)
        if wall_hit or rc == runner_mod.EXIT_TIMEOUT or rc == -signal.SIGXCPU:
            return JobResult(status="timeout", detail="cpu or wall limit", **base)
        if len(stdout) > MAX_STDOUT:
            return JobResult(status="protocol", detail="stdout over cap", **base)
        if rc != 0:
            return JobResult(status="crash", detail=stderr[-500:], **base)
        return self._parse(stdout, nonce, base, n)

    @staticmethod
    def _parse(stdout: bytes, nonce: str, base: dict, n: int) -> JobResult:
        text = stdout.decode("utf-8", "replace")
        mark = runner_mod.MARK
        if not (text.startswith(mark) and text.endswith("\n") and text.count("\n") == 1):
            return JobResult(status="protocol", detail="malformed result line", **base)
        try:
            data = json.loads(text[len(mark):])
        except ValueError:
            return JobResult(status="protocol", detail="bad json", **base)
        if not isinstance(data, dict) or data.get("nonce") != nonce:
            return JobResult(status="protocol", detail="nonce mismatch", **base)
        if data.get("policy_error"):
            return JobResult(status="policy", policy_error=str(data["policy_error"])[:300], **base)
        raw = data.get("results")
        if not isinstance(raw, list) or len(raw) != n:
            return JobResult(status="protocol", detail="result count mismatch", **base)
        results = []
        for r in raw:
            if not isinstance(r, dict) or r.get("status") not in ("ok", "error", "bad_input", "bad_output", "timeout"):
                return JobResult(status="protocol", detail="bad result entry", **base)
            rep = r.get("repr")
            if r["status"] == "ok" and not isinstance(rep, str):
                return JobResult(status="protocol", detail="missing repr", **base)
            err = r.get("error")
            results.append(CallResult(status=r["status"], repr=rep if isinstance(rep, str) else None,
                                      error=str(err)[:100] if err is not None else None))
        cpu = data.get("cpu_s")
        cpu_s = float(cpu) if type(cpu) in (int, float) and math.isfinite(cpu) and cpu >= 0 else None
        return JobResult(status="ok", results=results, cpu_s=cpu_s, **base)
