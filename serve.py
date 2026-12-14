#!/usr/bin/env python
"""Production server: granian, QLMT_WORKERS processes, HTTPS/2 unless QLMT_MTPROTO=http."""

from qleverlux.server import serve

if __name__ == "__main__":
    serve()
