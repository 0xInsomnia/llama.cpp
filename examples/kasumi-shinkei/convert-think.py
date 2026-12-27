"""Stream the pinned Think checkpoint into a Shinkei-specific GGUF v3."""
import argparse
import ctypes as C
import hashlib
import json
import math
from pathlib import Path
import pickletools
import struct
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HASHES = json.loads(Path(__file__).with_name("think-sha256.json").read_text())
HEADER = 128 * 1024


def verify(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != HASHES[path.name]:
            raise ValueError(f"{path.name}: not the pinned Think revision")


def metadata(data):
    # Parse only the data structures present in this pinned BF16 archive.
    # No pickle.load, torch imports, dynamic constructors or repository code.
    mark, memo, stack = object(), {}, []
    for op, arg, _ in pickletools.genops(data):
        code = op.name
        if code == "PROTO":
            if arg != 2:
                raise ValueError("Unexpected pickle protocol")
        elif code in ("BININT", "BININT1", "BININT2", "BINUNICODE", "GLOBAL"):
            stack.append(arg)
        elif code == "MARK":
            stack.append(mark)
        elif code == "NEWFALSE":
            stack.append(False)
        elif code == "EMPTY_TUPLE":
            stack.append(())
        elif code in ("BINPUT", "LONG_BINPUT"):
            memo[arg] = stack[-1]
        elif code in ("BINGET", "LONG_BINGET"):
            stack.append(memo[arg])
        elif code in ("TUPLE1", "TUPLE2"):
            n = int(code[-1])
            stack[-n:] = [tuple(stack[-n:])]
        elif code in ("TUPLE", "SETITEMS"):
            i = len(stack) - 1
            while stack[i] is not mark:
                i -= 1
            values = stack[i+1:]
            del stack[i:]
            if code == "TUPLE":
                stack.append(tuple(values))
            else:
                stack[-1].update(zip(values[::2], values[1::2], strict=True))
        elif code == "SETITEM":
            value, key = stack.pop(), stack.pop()
            stack[-1][key] = value
        elif code == "BINPERSID":
            if stack[-1][:2] != ("storage", "torch BFloat16Storage"):
                raise ValueError("Unexpected storage")
        elif code == "REDUCE":
            args, fn = stack.pop(), stack.pop()
            if fn == "collections OrderedDict" and args == ():
                stack.append({})
            elif fn == "torch._utils _rebuild_tensor_v2":
                storage, offset, shape, stride, *_ = args
                if (offset or len(shape) not in (1, 2) or math.prod(shape) != storage[4]
                        or stride != ((shape[1], 1) if len(shape) == 2 else (1,))):
                    raise ValueError(f"Unexpected storage layout {args}")
                stack.append((storage[2], shape))
            else:
                raise ValueError(fn)
        elif code == "STOP" and len(stack) == 1:
            return stack[0]
        else:
            raise ValueError(code)
    raise ValueError("Missing STOP")


def tensors(path):
    verify(path)
    with zipfile.ZipFile(path) as archive:
        root = path.stem + "/"
        meta = metadata(archive.read(root + "data.pkl"))
        for name, (key, shape) in meta.items():
            entry = archive.getinfo(root + "data/" + key)
            if entry.file_size != math.prod(shape) * 2:
                raise ValueError(name)
            with archive.open(entry) as stream:
                yield name, shape, stream


def string(s):
    data = s.encode()
    return struct.pack("<Q", len(data)) + data


def write_header(f, records):
    meta = {"general.architecture": "shinkei", "general.name": "SpikingBrain-2.0-think",
            "shinkei.profile": "rsft-36-v1", "shinkei.source_index_sha256": HASHES["pytorch_model.bin.index.json"]}
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(records), len(meta)+1)
    for k, v in meta.items():
        header += string(k) + struct.pack("<I", 8) + string(v)
    info = bytearray()
    for name, shape, kind, offset in records:
        info += string(name) + struct.pack("<I", len(shape))
        info += b"".join(struct.pack("<Q", n) for n in reversed(shape))
        info += struct.pack("<IQ", kind, offset)
    header += string("shinkei.padding") + struct.pack("<I", 8)
    pad = HEADER - len(info) - len(header) - 8
    if pad < 0:
        raise ValueError("Header reservation too small")
    f.seek(0)
    f.write(header + string(" " * pad) + info)


def convert(args):
    if sys.byteorder != "little":
        raise ValueError("Little endian host required")
    root = args.directory
    for name in ("config.json", "pytorch_model.bin.index.json", "tokenizer.json"):
        verify(root / name)
    index = json.loads((root / "pytorch_model.bin.index.json").read_text())["weight_map"]
    quant = C.CDLL(str(args.library.resolve())).ggml_quantize_chunk
    quant.argtypes = [C.c_int, C.c_void_p, C.c_void_p, C.c_int64, C.c_int64, C.c_int64, C.c_void_p]
    quant.restype = C.c_size_t
    records, seen = [], set()
    tmp = args.output.with_suffix(".gguf.partial")
    if args.output.exists() or tmp.exists():
        raise FileExistsError("Choose a fresh output path")
    with tmp.open("xb") as f, ThreadPoolExecutor(4) as pool:
        f.seek(HEADER)
        for file in sorted(set(index.values())):
            path = root / file
            for name, shape, stream in tensors(path):
                if name in seen or index.get(name) != file:
                    raise ValueError(name)
                seen.add(name)
                rows, cols = (1, shape[0]) if len(shape) == 1 else shape
                kind = 0 if len(shape) == 1 or rows <= 64 else (
                    8 if cols % 256 or "lora_" in name else
                    14 if name in ("model.embeddings.weight", "lm_head.weight") or
                    name.endswith(("v_proj.weight", "down_proj.weight")) else 12)
                records.append((name, shape, kind, f.tell() - HEADER))

                def encode(src):
                    if kind == 0:
                        return src
                    size = {8: 34, 12: 144, 14: 210}[kind]
                    dst = np.empty(src.size // (32 if kind == 8 else 256) * size, np.uint8)
                    n = quant(kind, src.ctypes.data, dst.ctypes.data, 0, src.size // cols, cols, None)
                    if n != dst.size:
                        raise ValueError(f"Quantization failed: {name}")
                    return dst

                for start in range(0, rows, 4096):
                    count = min(rows-start, 4096) * cols
                    raw = np.frombuffer(stream.read(count*2), dtype="<u2", count=count)
                    x = (raw.astype(np.uint32) << 16).view(np.float32).reshape(-1, cols)
                    if not np.isfinite(x).all():
                        raise ValueError(name)
                    for part in pool.map(encode, np.array_split(x, min(4, len(x)))):
                        f.write(part)
                f.write(bytes(-f.tell() % 32))
            print(file, len(records), f.tell(), flush=True)
        if seen != set(index):
            raise ValueError(set(index) - seen)
        write_header(f, records)
    tmp.rename(args.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("library", type=Path, help="local shared ggml-base library")
    p.add_argument("output", type=Path)
    convert(p.parse_args())
