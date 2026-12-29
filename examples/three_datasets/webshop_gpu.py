"""Serve one GPU-resident term-by-product score matrix to local Ray workers."""

import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import torch


class ProductIndex:
    def __init__(self, data):
        self.docs = data["docs"]
        self.terms = {term: i for i, term in enumerate(data["rows"])}
        matrix = np.zeros((len(self.terms), len(self.docs)), dtype=np.float32)
        for i, row in enumerate(data["rows"].values()):
            for col, weight in row:
                matrix[i, col] = weight
        self.weights = torch.from_numpy(matrix).cuda()
        for tokens, expected in data["checks"]:
            actual = self.search(tokens)
            if actual != expected:
                raise ValueError(f"Lucene ranking mismatch for {tokens}: {actual[:5]} vs {expected[:5]}")

    def search(self, tokens):
        indices = [self.terms[token] for token in tokens if token in self.terms]
        if not indices:
            return []
        scores = self.weights[indices].sum(dim=0)
        # Preserve Lucene's ascending product ID tie break.
        top = scores.argsort(descending=True, stable=True)[:50]
        return [self.docs[i] for i in top[scores[top] > 0].tolist()]


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        size = int(self.headers.get("Content-Length", "0"))
        if not 0 < size <= 65536:
            return self.send_error(400)
        try:
            tokens = json.loads(self.rfile.read(size))
            if not isinstance(tokens, list) or len(tokens) > 1024 or not all(isinstance(t, str) for t in tokens):
                return self.send_error(400)
        except ValueError:
            return self.send_error(400)
        result = json.dumps(self.server.index.search(tokens)).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(result)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    with open(sys.argv[1]) as source:
        index = ProductIndex(json.load(source))
    print("WebShop GPU index:", index.weights.shape, index.weights.device, flush=True)
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        server.index = index
        Path(sys.argv[2]).write_text(str(server.server_port))
        server.serve_forever()
