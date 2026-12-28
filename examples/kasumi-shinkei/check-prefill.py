"""Compare two host decoders with one exact 5B GGUF. No decoded text is logged."""
import argparse
import re
import statistics
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument("reference")
parser.add_argument("candidate")
parser.add_argument("model")
parser.add_argument("--threads", type=int, default=5)
parser.add_argument("--runs", type=int, default=6)
cases=parser.add_mutually_exclusive_group()
cases.add_argument("--mobile",action="store_true",help="17-token Think input and 32 tokens, 1536 vs 512 slots")
cases.add_argument("--long-only", action="store_true", help="Repeat the 139-token case only")
opt = parser.parse_args()
if opt.runs < 1:
    parser.error("--runs must be positive")
# A fixed Fast prompt and a synthetic extension crossing the ring boundary.
short = [151644, 872, 198, 446, 13561, 2218, 220, 19, 10, 19,
         151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271]
long = short[:3] + ([220, 19, 10, 19] * 30) + short[3:]


def run(version, ids, count):
    exe = (opt.reference, opt.candidate)[version]
    capacity = "512" if version and opt.mobile else "1536"
    p = subprocess.run([exe, opt.model, str(count), str(opt.threads), capacity],
                       input=" ".join(map(str, ids)), text=True, capture_output=True, check=True)
    time = float(re.search(r"seconds=([0-9.]+)", p.stderr).group(1))
    output = [int(x) for x in p.stdout.split()]
    if opt.mobile and len(output)!=count:
        raise RuntimeError("Incomplete benchmark")
    if not output:
        raise RuntimeError("Empty result")
    return output, time


def compare(ids, count, repeats):
    times = [[], []]
    expected = None
    for i in range(repeats):
        for version in (i % 2, 1 - i % 2):
            tokens, elapsed = run(version, ids, count)
            if expected is None:
                expected = tokens
            if tokens != expected:
                raise RuntimeError("Different token sequence")
            times[version].append(elapsed)
    old, new = map(statistics.median, times)
    print(f"PASS prompt={len(ids)} generated={len(expected)} runs={repeats} "
          f"median={old:.3f}s -> {new:.3f}s delta={(new / old - 1) * 100:+.1f}%", flush=True)
    print("seconds", times, flush=True)


if opt.mobile:
    compare(short[:-3]+[198], 32, opt.runs)
elif opt.long_only:
    compare(long, 8, opt.runs)
else:
    compare(short, 1, opt.runs)
    compare(short, 16, 2)
    compare(long, 8, 1)
