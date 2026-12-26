"""Preview the website: python scripts/serve_site.py [port]   (or: make site PORT=8001)

Like `python -m http.server --directory docs`, but it tells the browser not to keep copies, so a refresh always
shows the files as they are now. Without that, a browser can pair a new page with an old script and draw nothing.
"""

import functools
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class NoCache(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    docs = Path(__file__).resolve().parents[1] / "docs"
    print(f"Serving {docs.name}/ at http://localhost:{port} (Ctrl+C to stop)")
    try:
        ThreadingHTTPServer(("127.0.0.1", port), functools.partial(NoCache, directory=str(docs))).serve_forever()
    except KeyboardInterrupt:
        pass
