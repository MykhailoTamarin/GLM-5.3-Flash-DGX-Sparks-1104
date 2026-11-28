#!/usr/bin/env python3
"""Baseline prefill/decode benchmark for the GLM-5.3-Flash DGX Spark recipe.

Reads TENSORFOLD_API_KEY from --api-key, the environment, or the recipe's .env (never printed), and sends
Authorization: Bearer on every request. Runs the same fixed prompts on every leg so token hashes and
throughput compare across TensorFold pins, patch stacks and settings.

Usage:
  python3 scripts/bench.py --label tf137
  python3 scripts/bench.py --label tf130-baseline --url http://127.0.0.1:8888
  python3 scripts/bench.py --label tf137 --loads 1,4,8 --trials 3 --max-tokens 250
  python3 scripts/bench.py --label tf137 --quick
  python3 scripts/bench.py --label tf137 --out docs/speed/bench-tf137.json

The output JSON carries meta (label, url, model, recipe commit, timestamp), prefill trials, decode trials
per stream count, and the greedy token_sha contract. Run it once per leg and compare the JSON files.
"""
import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_env(path):
    out = {}
    try:
        fh = open(path, encoding="utf-8")
    except OSError:
        return out
    with fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:]
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            out[key.strip()] = value
    return out


ENV = read_env(os.path.join(ROOT, ".env"))
if not ENV:
    ENV = read_env(os.path.join(os.getcwd(), ".env"))


def env_or(name, default):
    return os.environ.get(name) or ENV.get(name) or default


def resolve_key(explicit):
    if explicit:
        return explicit
    return os.environ.get("TENSORFOLD_API_KEY") or ENV.get("TENSORFOLD_API_KEY")


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def request(url, body, key, timeout=1800):
    data = json.dumps(body).encode()
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:500]
        if exc.code in (401, 403):
            raise SystemExit(
                "authentication failed (HTTP %d): set TENSORFOLD_API_KEY or --api-key. %s"
                % (exc.code, detail)
            )
        raise SystemExit("HTTP %d from %s: %s" % (exc.code, url, detail))
    except urllib.error.URLError as exc:
        raise SystemExit("cannot reach %s: %s" % (url, exc.reason))


def chat_url(base):
    return base.rstrip("/") + "/v1/chat/completions"


def run_stream(base, model, key, prompt, max_tokens, temperature=0.0, thinking=False):
    body = {
        "model": model,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": thinking},
        "messages": [{"role": "user", "content": prompt}],
    }
    t0 = time.time()
    first = last = None
    usage = None
    sha = None
    text = []
    with request(chat_url(base), body, key) as resp:
        for line in resp:
            if not line.startswith(b"data: ") or b"[DONE]" in line:
                continue
            try:
                chunk = json.loads(line[6:])
            except json.JSONDecodeError:
                continue
            now = time.time()
            for choice in chunk.get("choices", []):
                piece = (choice.get("delta") or {}).get("content") or ""
                if piece:
                    if first is None:
                        first = now
                    last = now
                    text.append(piece)
            if chunk.get("usage"):
                usage = chunk["usage"]
            tf = chunk.get("tensorfold") or {}
            if tf.get("token_sha"):
                sha = tf["token_sha"]
    t1 = time.time()
    usage = usage or {}
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    ttft = (first - t0) if first is not None else None
    decode_tps = None
    if completion_tokens and first is not None and last is not None and last > first:
        decode_tps = (completion_tokens - 1) / (last - first)
    prefill_tps = (prompt_tokens / ttft) if prompt_tokens and ttft and ttft > 0 else None
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached,
        "ttft_s": ttft,
        "total_s": t1 - t0,
        "decode_tps": decode_tps,
        "prefill_tps": prefill_tps,
        "token_sha": sha,
        "first": first,
        "last": last,
        "head": "".join(text)[:80],
    }


def fresh_words(count, seed):
    rng = random.Random(seed)
    vocab = (
        "the of and to in is it for on with as by at from that this which these those many some other first "
        "last next".split()
    )
    vocab += ["w%d" % rng.randrange(1000000) for _ in range(600)]
    return " ".join(rng.choice(vocab) for _ in range(count))


def prefill_trial(base, model, key, words, trial):
    prompt = "Summarise in one word:\n" + fresh_words(words, 1000 + trial * 17 + words)
    result = run_stream(base, model, key, prompt, 1, temperature=0.0, thinking=False)
    result["label"] = "~%d words" % words
    result["trial"] = trial
    return result


DECODE_PROMPTS = [
    "Write five detailed paragraphs about the history of ocean navigation.",
    "Explain how a modern operating system schedules threads. Be thorough and use several paragraphs.",
    "Describe the engineering of suspension bridges in five paragraphs.",
    "Write five paragraphs on the development of the printing press and its consequences.",
    "Write a complete Python module implementing an LRU cache with TTL, type hints and docstrings, plus unit tests.",
    "Explain how a B-tree differs from a hash index, with examples, in several paragraphs.",
    "Describe the water cycle in five paragraphs for a general audience.",
    "Write five paragraphs about the invention of the transistor and its impact.",
]


def decode_round(base, model, key, streams, max_tokens, round_index):
    results = [None] * streams

    def worker(index):
        prompt = DECODE_PROMPTS[(round_index * streams + index) % len(DECODE_PROMPTS)]
        results[index] = run_stream(base, model, key, prompt, max_tokens, temperature=0.0, thinking=False)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(streams)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    firsts = [r["first"] for r in results if r["first"] is not None]
    lasts = [r["last"] for r in results if r["last"] is not None]
    first = min(firsts) if firsts else None
    last = max(lasts) if lasts else None
    tokens = sum(r["completion_tokens"] or 0 for r in results)
    wall = last - first if last is not None and first is not None and last > first else None
    return {
        "streams": streams,
        "round": round_index,
        "total_tps": (tokens / wall) if wall else None,
        "sum_stream_tps": sum(r["decode_tps"] or 0 for r in results),
        "ttft_max_s": max((r["ttft_s"] or 0) for r in results),
        "ttft_mean_s": statistics.mean((r["ttft_s"] or 0) for r in results),
        "completion_tokens": tokens,
        "sha": [r["token_sha"] for r in results],
        "per_stream": [
            {
                "decode_tps": r["decode_tps"],
                "ttft_s": r["ttft_s"],
                "completion_tokens": r["completion_tokens"],
                "token_sha": r["token_sha"],
            }
            for r in results
        ],
    }


CONTRACT = {
    "prose": "In exactly three sentences, explain why the sky appears blue.",
    "code": "Write a Python function that merges two sorted lists into one sorted list. Code only.",
    "boundary": "Reply with exactly one word: ready",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", default="bench", help="name this leg (written into the JSON and the summary)")
    parser.add_argument("--url", default="http://127.0.0.1:" + env_or("PORT", "8888"), help="server base URL")
    parser.add_argument("--model", default=env_or("SERVED_NAME", "GLM-5.3-Flash"), help="model id sent in requests")
    parser.add_argument("--api-key", default=None, help="bearer key (default: TENSORFOLD_API_KEY or .env)")
    parser.add_argument("--loads", default="1,4,8", help="comma-separated stream counts for decode")
    parser.add_argument("--trials", type=int, default=3, help="rounds per load (default 3)")
    parser.add_argument("--max-tokens", type=int, default=250, help="decode reply cap (default 250)")
    parser.add_argument("--prefill-words", default="6200,25000", help="comma-separated cold-prompt word counts")
    parser.add_argument("--quick", action="store_true", help="1 trial, loads 1,4, one prefill size")
    parser.add_argument("--thinking", action="store_true", help="enable thinking (default off, as the harness)")
    parser.add_argument("--out", default=None, help="JSON output path (default docs/speed/bench-<label>.json)")
    args = parser.parse_args()

    loads = [int(x) for x in args.loads.split(",") if x.strip()]
    prefill_words = [int(x) for x in args.prefill_words.split(",") if x.strip()]
    trials = 1 if args.quick else args.trials
    if args.quick:
        loads = [x for x in loads if x in (1, 4)] or [1, 4]
        prefill_words = prefill_words[:1]

    key = resolve_key(args.api_key)
    if not key:
        print("warning: no TENSORFOLD_API_KEY or --api-key; requests go unauthenticated", file=sys.stderr)

    url = args.url.rstrip("/")
    out_path = args.out or os.path.join(ROOT, "docs", "speed", "bench-%s.json" % args.label)
    started = datetime.now(timezone.utc).isoformat()

    print("[%s] %s model=%s" % (args.label, url, args.model), flush=True)
    run_stream(url, args.model, key, "Reply with exactly: ready", 8, temperature=0.0, thinking=False)

    prefill = []
    for words in prefill_words:
        for trial in range(trials):
            result = prefill_trial(url, args.model, key, words, trial)
            prefill.append(result)
            print(
                "  prefill %s trial %d: %s tok, TTFT %.2fs -> %.0f tok/s (cached=%s)"
                % (
                    result["label"],
                    trial + 1,
                    result["prompt_tokens"],
                    result["ttft_s"] or 0,
                    result["prefill_tps"] or 0,
                    result["cached_tokens"],
                ),
                flush=True,
            )

    decode = {}
    for streams in loads:
        rounds = []
        for round_index in range(trials):
            result = decode_round(url, args.model, key, streams, args.max_tokens, round_index)
            rounds.append(result)
            print(
                "  decode %d streams trial %d: %.1f tok/s total (sum of streams %.1f), TTFT max %.2fs"
                % (
                    streams,
                    round_index + 1,
                    result["total_tps"] or 0,
                    result["sum_stream_tps"] or 0,
                    result["ttft_max_s"] or 0,
                ),
                flush=True,
            )
        decode[str(streams)] = rounds

    contract = {}
    for name, prompt in CONTRACT.items():
        result = run_stream(url, args.model, key, prompt, 64, temperature=0.0, thinking=False)
        contract[name] = {
            "token_sha": result["token_sha"],
            "completion_tokens": result["completion_tokens"],
            "head": result["head"],
        }
        print("  contract %s: sha=%s" % (name, result["token_sha"]), flush=True)

    report = {
        "meta": {
            "label": args.label,
            "url": url,
            "model": args.model,
            "recipe_commit": git_commit(),
            "started": started,
            "finished": datetime.now(timezone.utc).isoformat(),
            "loads": loads,
            "trials": trials,
            "max_tokens": args.max_tokens,
            "prefill_words": prefill_words,
            "thinking": args.thinking,
            "python": sys.version.split()[0],
        },
        "prefill": prefill,
        "decode": decode,
        "contract": contract,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, sort_keys=True)
        fh.write("\n")
    print("wrote %s" % out_path, flush=True)


if __name__ == "__main__":
    main()
