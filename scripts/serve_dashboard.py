"""Serve BovineGuard outputs folder on a local HTTP port."""

import argparse
import http.server
import os
import socketserver
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default=os.path.join(ROOT, "outputs"))
    p.add_argument("--port", type=int, default=8000)
    return p.parse_args()


def main():
    args = parse_args()
    os.chdir(args.dir)
    handler = http.server.SimpleHTTPRequestHandler
    with socketserver.TCPServer(("", args.port), handler) as httpd:
        print(f"Serving {args.dir} at http://localhost:{args.port}/dashboard.html")
        httpd.serve_forever()


if __name__ == "__main__":
    main()
