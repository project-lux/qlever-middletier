"""Running the middle tier.

Four ways to start it, sharing one set of server settings:

* ``serve()``        - granian, ``QLMT_WORKERS`` processes, TLS with HTTP/2 when
                       ``QLMT_MTPROTO`` is https. The default, and what serve.py runs.
* ``serve_dev()``    - uvicorn, plain HTTP, single process. The dev loop.
* ``serve_https()``  - hypercorn with HTTP/2 and TLS, single process.
* ``run_workers()``  - hypercorn, multiple worker processes.

granian replaced hypercorn as the default: on four workers it served 25-55% more
requests a second over HTTP/1.1 and 1.5-5 times as many over HTTPS/2, for up to half
the CPU per request, with identical responses. hypercorn is no longer a requirement;
``pip install hypercorn`` to use the last two.

Connection pools are opened by the application's lifespan handler, so none of
these has to remember to do it.
"""

from __future__ import annotations

import asyncio
import os

import uvloop

from qleverlux import sidecar
from qleverlux.settings import WORKER_PROCESSES_ENV, load_settings


def _hypercorn():
    try:
        import hypercorn  # noqa: F401
    except ImportError:
        raise SystemExit("hypercorn is not installed (pip install hypercorn); "
                         "the default server, serve.py, uses granian") from None


def _hypercorn_config(settings, *, tls=True, workers=None):
    _hypercorn()
    from hypercorn.config import Config as HyperConfig

    hconfig = HyperConfig()
    hconfig.bind = [f"{settings.mthost}:{settings.mtport}"]
    hconfig.loglevel = settings.log_level
    hconfig.accesslog = "-"
    hconfig.errorlog = "-"
    if tls:
        hconfig.certfile = f"files/{settings.cert_name}.pem"
        hconfig.keyfile = f"files/{settings.cert_name}-key.pem"
    hconfig.queue_size = settings.queue_size
    hconfig.backlog = settings.backlog
    hconfig.read_timeout = settings.read_timeout
    hconfig.max_app_queue_size = settings.max_app_queue_size
    if workers is not None:
        hconfig.workers = workers
        hconfig.worker_class = "uvloop"
        hconfig.reload = False
        hconfig.application_path = "qleverlux.app:app"
    return hconfig


def serve(settings=None, *, tls=None, access_log=True):
    """granian (a Rust HTTP server) with ``settings.workers`` processes.

    HTTP/1.1, and over TLS HTTP/2 by ALPN, as hypercorn did. TLS unless
    ``QLMT_MTPROTO`` is http, with the same certificate files hypercorn read.
    """
    from pathlib import Path

    from granian import Granian
    from granian.http import HTTP1Settings

    settings = settings if settings is not None else load_settings()
    if tls is None:
        tls = settings.mtproto.lower() != "http"
    workers = max(1, settings.workers)
    # inherited by the workers, which each take that share of the QLever limits
    os.environ[WORKER_PROCESSES_ENV] = str(workers)
    certs = {}
    if tls:
        # granian wants Paths; a str fails inside it with "no attribute 'resolve'"
        certs = dict(ssl_cert=Path(f"files/{settings.cert_name}.pem"),
                     ssl_key=Path(f"files/{settings.cert_name}-key.pem"),
                     # granian's default is 1.3 only; hypercorn takes 1.2, and so must this, or
                     # a client hypercorn served (macOS Security.framework, say) is refused
                     ssl_protocol_min="tls1.2")
    print(f"Starting granian {'https' if tls else 'http'} with {workers} workers "
          f"on {settings.mthost}:{settings.mtport}...")
    Granian(
        "qleverlux.app:app",
        address=settings.mthost,
        port=settings.mtport,
        interface="asgi",
        workers=workers,
        loop="uvloop",
        http="auto",
        websockets=False,  # no route uses them; less to attack (PYSEC-2026-2503 was in them)
        backlog=settings.backlog,
        http1_settings=HTTP1Settings(header_read_timeout=settings.read_timeout * 1000),
        log_level=settings.log_level.lower(),
        log_access=access_log,  # on, as hypercorn's accesslog "-"
        respawn_failed_workers=True,
        **certs,
    ).serve()


def serve_dev(settings=None, port=None):
    """uvicorn over plain HTTP, for development.

    Listens on ``settings.mtport`` unless ``port`` is given.
    """
    import uvicorn

    from qleverlux.app import app

    settings = settings if settings is not None else load_settings()
    if port is None:
        port = settings.mtport

    async def main():
        uvloop.install()
        config = uvicorn.Config(app)
        config.host = settings.mthost
        config.port = port
        server = uvicorn.Server(config)
        await server.serve()

    print(f"Starting uvicorn http server on {settings.mthost}:{port} ...")
    asyncio.run(main())


def serve_https(settings=None):
    """hypercorn with HTTP/2 and TLS, single process."""
    _hypercorn()
    from hypercorn.asyncio import serve as hypercorn_serve

    from qleverlux.app import app

    settings = settings if settings is not None else load_settings()
    hconfig = _hypercorn_config(settings)

    async def main():
        uvloop.install()
        await hypercorn_serve(app, hconfig)

    print("Starting hypercorn https/2 server...")
    asyncio.run(main())


def run_workers(settings=None):
    """hypercorn with several worker processes."""
    _hypercorn()
    from hypercorn.run import run as hypercorn_run

    settings = settings if settings is not None else load_settings()
    # inherited by the workers, which each take that share of the QLever limits
    os.environ[WORKER_PROCESSES_ENV] = str(max(1, settings.workers))
    uvloop.install()
    print(f"Starting hypercorn with {settings.workers} workers...")
    hypercorn_run(_hypercorn_config(settings, workers=settings.workers))


MODES = {"--dev": serve_dev, "--hypercorn": serve_https, "--hypercorn-workers": run_workers}


def main(argv=None):
    """``python -m qleverlux.server [--dev | --hypercorn | --hypercorn-workers]``, granian otherwise.

    Every mode also starts the vector service, if one is configured (``sidecar``).

    The mode flags are not settings, so ``--workers 8`` is the worker count, as anywhere else.
    """
    import sys

    argv = sys.argv[1:] if argv is None else argv
    settings = load_settings(argv)
    run = next((MODES[a] for a in argv if a in MODES), serve)
    with sidecar.running(settings):
        run(settings)


if __name__ == "__main__":
    main()
