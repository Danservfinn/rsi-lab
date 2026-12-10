"""Minimal Seatbelt (sandbox-exec) profile for running untrusted Python.

Approach adapted from Octopus-SI-OS's verifier sandbox (MIT; see NOTICE), but
narrower: deny everything, then allow only what CPython needs to start, found
empirically on macOS 26.5 and pinned by tests/test_sandbox_security.py:

- Apple's dyld bootstrap rules (dyld-support.sb: cryptex reads and maps),
- exec + read + map of the interpreter binary itself,
- reads of the interpreter's stdlib directory.

No file writes, no scratch directory, no network, no IPC, no mach lookups, no
fork/spawn. Parent-directory metadata is not granted at all (Octopus's
per-parent `subpath` rules would expose metadata for all of /Users).
"""

PROFILE_TEMPLATE = """(version 1)
(deny default)
(import "dyld-support.sb")
(allow process-exec (literal "{python}"))
(allow file-read* file-map-executable (literal "{python}"))
(allow file-read* (subpath "{stdlib}"))
"""


def _q(path: str) -> str:
    if any(c in path for c in '"\\\n'):
        raise ValueError(f"unsafe path for profile: {path!r}")
    return path


def build_profile(python: str, stdlib: str) -> str:
    return PROFILE_TEMPLATE.format(python=_q(python), stdlib=_q(stdlib))
