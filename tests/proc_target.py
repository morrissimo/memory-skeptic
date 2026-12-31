"""Subprocess entry for the kill harness (``tests/proc_harness.py``).

Usage: ``python tests/proc_target.py <module:function> <checkpoint_dir> <json args>``

Puts ``hooks/`` and ``tests/`` on ``sys.path``, replaces ``memory_check._checkpoint``
with a marker-file handshake, installs the SIGTERM handler, then calls the target:

- ``memory_check:main`` gets the JSON args as its stdin (the hook input), the process
  environment and the current time; its return value is the exit status.
- Any other target is called as ``function(args)``; its JSON-encoded return value is
  printed on stdout and the exit status is 0.

Handshake: the n-th checkpoint reached (counting from 0) creates
``<checkpoint_dir>/<n:03d>-<name>.at``, then waits for ``<n:03d>-<name>.go``. Numbering
tells repeated names apart. If no ``.go`` arrives within ``GO_WAIT`` seconds the harness
is gone, and the process exits with status 3 rather than linger.
"""

from __future__ import annotations

import argparse
import importlib
import io
import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "hooks"), str(HERE)]

import memory_check  # noqa: E402

GO_WAIT = 60.0
POLL = 0.005
ORPHANED = 3


def marker_checkpoint(cp_dir: Path) -> Callable[[str], None]:
    """Build the replacement ``_checkpoint``: production assertion, then the marker handshake."""
    orig = memory_check._checkpoint
    seq = 0

    def checkpoint(name: str) -> None:
        """Announce ``name`` with a ``.at`` marker and wait for the harness's ``.go``."""
        nonlocal seq
        orig(name)  # keeps the I4 assertion: no lock held at a checkpoint
        stem = f"{seq:03d}-{name}"
        seq += 1
        (cp_dir / f"{stem}.at").touch()
        go = cp_dir / f"{stem}.go"
        deadline = time.monotonic() + GO_WAIT
        while not go.exists():
            if time.monotonic() > deadline:
                os._exit(ORPHANED)
            time.sleep(POLL)  # a SIGTERM raises Terminated from here

    return checkpoint


def main(argv: list[str] | None = None) -> int:
    """Parse the command line, install the checkpoint and the SIGTERM handler, run the target."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("target", help="module:function")
    parser.add_argument("checkpoint_dir", type=Path)
    parser.add_argument("args", help="JSON arguments")
    ns = parser.parse_args(argv)
    memory_check._checkpoint = marker_checkpoint(ns.checkpoint_dir)
    memory_check.install_terminate_handler()
    module_name, func_name = ns.target.split(":")
    func = getattr(importlib.import_module(module_name), func_name)
    if ns.target == "memory_check:main":
        return func(io.StringIO(ns.args), sys.stdout, dict(os.environ), time.time())
    print(json.dumps(func(json.loads(ns.args))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
