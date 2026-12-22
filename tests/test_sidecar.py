"""The vector service started with the server: when it is, and that it stops with it."""

import os
import signal
import socket
import subprocess
import sys
import time

import pytest

from qleverlux import sidecar
from qleverlux.settings import load_settings


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def settings(tmp_path):
    return load_settings([]).model_copy(update={
        "vector_service": f"http://127.0.0.1:{free_port()}/sparql", "vector_store": str(tmp_path),
        "vector_autostart": True, "vector_python": "/some/python", "vector_args": "--device cpu"})


def test_the_command_follows_the_settings(settings, tmp_path):
    port = settings.vector_service.split(":")[2].split("/")[0]
    assert sidecar.command(settings) == [
        "/some/python", "-m", "sparql_service", "--store", str(tmp_path),
        "--host", "127.0.0.1", "--port", port, "--device", "cpu"]


def test_a_relative_store_is_relative_to_the_server(settings, tmp_path, monkeypatch):
    (tmp_path / "v.lmdb").mkdir()
    monkeypatch.chdir(tmp_path)
    cmd = sidecar.command(settings.model_copy(update={"vector_store": "v.lmdb"}))
    assert os.path.samefile(cmd[4], tmp_path / "v.lmdb") and os.path.isabs(cmd[4])


@pytest.mark.parametrize("change", [
    {"vector_service": ""}, {"vector_autostart": False}, {"vector_store": ""},
    {"vector_store": "/no/such/store"}, {"vector_service": "http://10.0.0.1:8081/sparql"}])
def test_nothing_to_start(settings, change):
    assert sidecar.command(settings.model_copy(update=change)) is None


def test_one_already_listening_is_used(settings):
    with socket.create_server(("127.0.0.1", 0)) as s:
        url = f"http://127.0.0.1:{s.getsockname()[1]}/sparql"
        assert sidecar.command(settings.model_copy(update={"vector_service": url})) is None


def test_a_missing_interpreter_does_not_stop_the_server(settings):
    with sidecar.running(settings) as process:
        assert process is None


def gone(pid):
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.1)
    return False


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_it_stops_when_the_server_is_signalled(sig):
    """SIGTERM ends a Python process without running any finally, unless it is handled."""
    server = (
        "import sys, time\n"
        "from qleverlux import sidecar\n"
        "sidecar.command = lambda s: [sys.executable, '-c', 'import time; time.sleep(60)']\n"
        "with sidecar.running(None) as p:\n"
        "    print('PID', p.pid, flush=True)\n"
        "    time.sleep(60)\n")
    with subprocess.Popen([sys.executable, "-c", server], cwd=sidecar.ROOT, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as process:
        pid = next(int(line.split()[1]) for line in process.stdout if line.startswith("PID"))
        process.send_signal(sig)
        process.wait(15)
    assert gone(pid)
