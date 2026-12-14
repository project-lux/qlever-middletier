#!/usr/bin/env python
"""Run the middle tier: ``python serve.py [--dev | --hypercorn | --hypercorn-workers] [settings flags]``.

With no mode, production: granian, QLMT_WORKERS processes, HTTPS/2 unless QLMT_MTPROTO=http.
``--dev`` is uvicorn, plain HTTP on QLMT_MTPORT, one process (it was uvicorn-serve.py).
The hypercorn modes need ``pip install hypercorn``. The same as ``python -m qleverlux.server``.
"""

from qleverlux.server import main

if __name__ == "__main__":
    main()
