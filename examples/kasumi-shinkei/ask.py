"""One greedy Think turn using the CPU decoder and the pinned tokenizer."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tokenizers import Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("decoder", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("question")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int, default=512)
    args = parser.parse_args()
    expected = json.loads(Path(__file__).with_name("think-sha256.json").read_text())
    if hashlib.sha256(args.tokenizer.read_bytes()).hexdigest() != expected["tokenizer.json"]:
        parser.error("Unexpected tokenizer revision")
    tok = Tokenizer.from_file(str(args.tokenizer))
    if hasattr(tok, "compile"):
        tok = tok.compile()
    question = args.question.strip()
    if not question or any(mark in question for mark in ("<|", "<think>", "</think>")):
        parser.error("Use a nonempty plain text question")
    prompt = f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    ids = tok.encode(prompt).ids
    context = len(ids) + args.limit
    if context > 4096 or args.limit < 1:
        parser.error("Choose a positive generation limit within the 4096-token context")
    cmd = [str(args.decoder.resolve()), str(args.model), str(args.limit), str(args.threads), str(context)]
    result = subprocess.run(cmd, input=" ".join(map(str, ids)), stdout=subprocess.PIPE,
                            text=True, check=True)
    tokens = list(map(int, result.stdout.split()))
    if 151668 not in tokens:
        raise SystemExit("No final answer within the generation limit")
    answer = tok.decode(tokens[tokens.index(151668)+1:], skip_special_tokens=True).strip()
    if not answer:
        raise SystemExit("Empty answer")
    print(answer)


if __name__ == "__main__":
    main()
