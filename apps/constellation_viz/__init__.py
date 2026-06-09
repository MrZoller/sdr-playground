"""Constellation & eye-diagram visualizer (Stage 4 teaching artifact).

A standalone web app (index.html + dsp.js) whose DSP is a verified port of the
numpy code in sdrkit. ``serve`` (exposed as the ``sdr-constellation`` console
script) starts a local static server and opens it in a browser.
"""

from __future__ import annotations

import errno
import http.server
import os
import socketserver
import sys
import webbrowser

HERE = os.path.dirname(os.path.abspath(__file__))


class _Server(socketserver.TCPServer):
    # Let a restart reclaim a port still in TIME_WAIT from a just-stopped
    # instance, rather than failing with "Address already in use".
    allow_reuse_address = True


def serve(port: int = 8000, open_browser: bool = True) -> None:
    """Serve the visualizer directory over HTTP and open it in a browser.

    A real server (rather than opening the file://) is needed so the page can
    fetch golden.json for its numpy self-check.
    """
    handler = lambda *a, **k: http.server.SimpleHTTPRequestHandler(*a, directory=HERE, **k)
    try:
        httpd = _Server(("127.0.0.1", port), handler)
    except OSError as e:
        if e.errno == errno.EADDRINUSE:
            print(
                f"Port {port} is already in use. Free it or pick another port "
                f"with --port <n>, e.g. sdr-constellation --port {port + 1}",
                file=sys.stderr,
            )
            raise SystemExit(1)
        raise
    with httpd:
        url = f"http://127.0.0.1:{port}/index.html"
        print(f"Serving constellation visualizer at {url}  (Ctrl-C to stop)")
        if open_browser:
            try:
                webbrowser.open(url)
            except Exception:
                pass
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nstopping.")


def main(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(
        prog="sdr-constellation",
        description="Serve the constellation & eye-diagram visualizer.")
    parser.add_argument("--port", type=int, default=8000, help="port (default 8000)")
    parser.add_argument("--no-browser", action="store_true", help="don't open a browser")
    args = parser.parse_args(argv)
    serve(port=args.port, open_browser=not args.no_browser)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
