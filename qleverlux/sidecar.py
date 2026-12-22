"""Starting the vector SERVICE (``sparql_service``) with the server, and stopping it with it.

The middle tier never imports the sidecar: it runs as its own process, on its own interpreter
(torch and the patched USearch stay out of this one). ``server.main`` starts it once, in the
parent of any worker processes, and does not wait for it: it listens only when it has warmed up,
and until then only ``similar`` searches fail.

It is started when ``QLMT_VECTOR_SERVICE`` is a loopback URL and ``QLMT_VECTOR_STORE`` names the
store. The URL is the one QLever calls, so any other host means a sidecar on another machine,
which is not ours to start. One already listening there is used as it is, and left running.
"""

from __future__ import annotations

import os
import shlex
import signal
import socket
import subprocess
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

#: The checkout: ``sparql_service`` is beside ``qleverlux``.
ROOT = Path(__file__).resolve().parent.parent
LOOPBACK = ("127.0.0.1", "localhost", "::1")
#: Seconds the sidecar has to stop. It ignores SIGTERM while it is warming up, hence a limit.
STOP_TIMEOUT = 10


def _say(message):
    print(f"Vector service: {message}", flush=True)


def _listening(host, port):
    try:
        with socket.create_connection((host, port), timeout=1):
            return True
    except OSError:
        return False


def interpreter(settings) -> str:
    """``QLMT_VECTOR_PYTHON``, else the vector venv beside the checkout, else this one."""
    if settings.vector_python:
        return settings.vector_python
    venv = ROOT.parent / "vectors" / ".venv" / "bin" / "python"
    return str(venv) if venv.exists() else sys.executable


def command(settings) -> list[str] | None:
    """The sidecar's command line, or None, having said why, when there is none to start."""
    if not settings.vector_service or not settings.vector_autostart:
        return None
    url = urlsplit(settings.vector_service)
    host, port = url.hostname, url.port or 80
    if host not in LOOPBACK:
        _say(f"{settings.vector_service} is on another host; not started here")
        return None
    if _listening(host, port):
        _say(f"already listening on {host}:{port}; using that one")
        return None
    if not settings.vector_store:
        _say("not started: set QLMT_VECTOR_STORE to the vector store's path")
        return None
    store = Path(settings.vector_store).absolute()  # the sidecar runs in the checkout, not here
    if not store.exists():
        _say(f"not started: there is no vector store at {store}")
        return None
    return [interpreter(settings), "-m", "sparql_service", "--store", str(store),
            "--host", host, "--port", str(port), *shlex.split(settings.vector_args)]


def _start(cmd) -> subprocess.Popen | None:
    # the store records its model, which must already be downloaded; HF_HUB_OFFLINE=0 allows it
    env = {"HF_HUB_OFFLINE": "1", **os.environ}
    try:
        # its own process group, so that stopping it also stops the child that warms the store
        process = subprocess.Popen(cmd, cwd=ROOT, env=env, start_new_session=True)
    except OSError as e:
        _say(f"not started: {e}")
        return None
    _say(f"starting (pid {process.pid}): {shlex.join(cmd)}")
    return process


def _stop(process):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except (ProcessLookupError, PermissionError):  # macOS: EPERM for a group of zombies
            pass
        try:
            process.wait(STOP_TIMEOUT)
            return
        except subprocess.TimeoutExpired:
            pass


def _exit(signum, frame):
    raise SystemExit(128 + signum)


@contextmanager
def running(settings):
    """The sidecar, if there is one to start, for as long as the block runs."""
    cmd = command(settings)
    process = _start(cmd) if cmd else None
    if process is None:
        yield None
        return

    stopping = threading.Event()

    def watch():
        code = process.wait()
        if not stopping.is_set():
            _say(f"exited with status {code}; `similar` searches will fail until it is started again")

    threading.Thread(target=watch, daemon=True, name="vector-service").start()
    # By default these end the process without running the finally below. uvicorn raises SIGTERM
    # again once it has shut down; granian installs its own handlers over these.
    for sig in (signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(sig) is signal.SIG_DFL:
            signal.signal(sig, _exit)
    try:
        yield process
    finally:
        stopping.set()
        _stop(process)
