"""Pack the verified byte-level tokenizer as a small Android asset."""
import hashlib
import json
from pathlib import Path
import struct
import sys

data = Path(sys.argv[1]).read_bytes()
expected = json.loads(Path(__file__).resolve().parents[1].joinpath("think-sha256.json").read_text())
if hashlib.sha256(data).hexdigest() != expected["tokenizer.json"]:
    raise ValueError("Wrong tokenizer revision")
t = json.loads(data)
model = t["model"]
vocab = model["vocab"]
alphabet = list(range(33,127)) + list(range(161,173)) + list(range(174,256))
inverse = {chr(i): i for i in alphabet}
for j, i in enumerate(b for b in range(256) if b not in alphabet):
    inverse[chr(256+j)] = i
pieces = [bytes(inverse[c] for c in s) for s in sorted(vocab, key=vocab.get)]
for item in t["added_tokens"]:
    assert item["id"] == len(pieces)
    pieces.append(item["content"].encode())
with open(sys.argv[2], "wb") as out:
    out.write(struct.pack(">I", len(pieces)))
    for piece in pieces:
        out.write(struct.pack(">H", len(piece)) + piece)
    out.write(struct.pack(">I", len(model["merges"])))
    for a, b in model["merges"]:
        out.write(struct.pack(">III", vocab[a], vocab[b], vocab[a+b]))
