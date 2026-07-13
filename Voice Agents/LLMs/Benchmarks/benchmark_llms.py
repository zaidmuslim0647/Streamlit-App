"""
LLM benchmark for voice agent candidate selection.
Tests: qwen2.5:14b, glm-4.7-flash:latest, llama3.1:8b, llama3:latest

Measures per-run:
    - TTFT (time to first token) — streamed, measured by wall clock
    - tokens/sec (decode speed) — from Ollama's eval_count/eval_duration
    - prompt eval speed — from prompt_eval_count/prompt_eval_duration
    - total wall-clock response time
    - VRAM usage at time of run (via `ollama ps`)

Outputs a CSV with every run, plus a summary table with medians.

Usage:
    python benchmark_llms.py
"""

import time
import json
import csv
import subprocess
import statistics
import requests
from datetime import datetime

OLLAMA_URL = "http://localhost:11434/api/chat"

MODELS = [
    "qwen2.5:14b",
    "glm-4.7-flash:latest",
    "llama3.1:8b",
    "llama3:latest",
]

# Prompts chosen to mirror actual voice-agent turns, not essay-length generations.
# Keep these short — that's what a voice agent will realistically see.
PROMPTS = [
    {
        "label": "trivial_factual",
        "messages": [{"role": "user", "content": "What's the capital of France? Answer in one short sentence."}],
    },
    {
        "label": "short_summary",
        "messages": [{"role": "user", "content": "In two sentences, explain what a POS system does."}],
    },
    {
        "label": "multi_turn_context",
        "messages": [
            {"role": "user", "content": "I'm building a wholesale store inventory system."},
            {"role": "assistant", "content": "Got it — what would you like help with for the inventory system?"},
            {"role": "user", "content": "Can items have different prices per branch? Answer briefly."},
        ],
    },
]

RUNS_PER_PROMPT = 6          # first run is discarded as warmup
WARMUP_RUNS = 1
OUTPUT_CSV = "llm_benchmark_results.csv"


def get_vram_usage(model_name: str) -> str:
    """Pull current VRAM info for the loaded model via `ollama ps`."""
    try:
        result = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=5)
        for line in result.stdout.splitlines():
            if model_name.split(":")[0] in line:
                return line.strip()
    except Exception as e:
        return f"error: {e}"
    return "not loaded"


def stream_chat(model: str, messages: list) -> dict:
    """
    Streams a chat completion from Ollama and measures TTFT manually,
    since true first-token latency requires streaming mode — the
    non-streaming eval_duration/eval_count only gives you an average.
    """
    payload = {"model": model, "messages": messages, "stream": True}

    start = time.perf_counter()
    first_token_time = None
    full_response = ""
    final_metrics = {}

    with requests.post(OLLAMA_URL, json=payload, stream=True, timeout=120) as resp:
        for line in resp.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            content = chunk.get("message", {}).get("content", "")

            if content and first_token_time is None:
                first_token_time = time.perf_counter()

            full_response += content

            if chunk.get("done"):
                final_metrics = chunk

    end = time.perf_counter()

    ttft_ms = (first_token_time - start) * 1000 if first_token_time else None
    total_wall_ms = (end - start) * 1000

    eval_count = final_metrics.get("eval_count", 0)
    eval_duration_ns = final_metrics.get("eval_duration", 1)
    prompt_eval_count = final_metrics.get("prompt_eval_count", 0)
    prompt_eval_duration_ns = final_metrics.get("prompt_eval_duration", 1)
    load_duration_ns = final_metrics.get("load_duration", 0)

    tokens_per_sec = eval_count / (eval_duration_ns / 1e9) if eval_duration_ns else 0
    prompt_tokens_per_sec = prompt_eval_count / (prompt_eval_duration_ns / 1e9) if prompt_eval_duration_ns else 0

    return {
        "ttft_ms": round(ttft_ms, 1) if ttft_ms else None,
        "total_wall_ms": round(total_wall_ms, 1),
        "tokens_per_sec": round(tokens_per_sec, 1),
        "prompt_tokens_per_sec": round(prompt_tokens_per_sec, 1),
        "eval_count": eval_count,
        "prompt_eval_count": prompt_eval_count,
        "load_duration_ms": round(load_duration_ns / 1e6, 1),
        "response_preview": full_response[:80].replace("\n", " "),
    }


def run_benchmark():
    rows = []

    for model in MODELS:
        print(f"\n{'='*60}\nBenchmarking: {model}\n{'='*60}")

        for prompt in PROMPTS:
            label = prompt["label"]
            messages = prompt["messages"]

            print(f"\n  Prompt: {label}")

            # Warmup run — discard, just to get model loaded into VRAM
            print("    Warming up...")
            stream_chat(model, messages)

            run_results = []
            for i in range(RUNS_PER_PROMPT):
                result = stream_chat(model, messages)
                run_results.append(result)
                print(f"    Run {i+1}: TTFT={result['ttft_ms']}ms  "
                      f"tok/s={result['tokens_per_sec']}  "
                      f"total={result['total_wall_ms']}ms")

                row = {
                    "model": model,
                    "prompt_label": label,
                    "run_index": i + 1,
                    "vram_status": get_vram_usage(model),
                    "timestamp": datetime.now().isoformat(),
                    **result,
                }
                rows.append(row)

            # Per-prompt median summary
            ttfts = [r["ttft_ms"] for r in run_results if r["ttft_ms"]]
            toksec = [r["tokens_per_sec"] for r in run_results]
            print(f"    --> median TTFT: {statistics.median(ttfts):.1f}ms | "
                  f"median tok/s: {statistics.median(toksec):.1f}")

    # Write full CSV
    if rows:
        with open(OUTPUT_CSV, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nFull results written to {OUTPUT_CSV}")

    print_summary(rows)


def print_summary(rows):
    print(f"\n{'='*70}\nSUMMARY (medians across all prompts, excluding warmup)\n{'='*70}")
    print(f"{'Model':<22}{'Med TTFT (ms)':<16}{'Med tok/s':<12}{'Med total (ms)':<16}")
    print("-" * 70)

    for model in MODELS:
        model_rows = [r for r in rows if r["model"] == model]
        ttfts = [r["ttft_ms"] for r in model_rows if r["ttft_ms"]]
        toksec = [r["tokens_per_sec"] for r in model_rows]
        totals = [r["total_wall_ms"] for r in model_rows]

        if not ttfts:
            continue

        print(f"{model:<22}{statistics.median(ttfts):<16.1f}"
              f"{statistics.median(toksec):<12.1f}{statistics.median(totals):<16.1f}")

    print("\nRun `ollama ps` separately right after each model's turn for precise VRAM snapshot,")
    print("since `ollama ps` only shows currently loaded models at query time.")


if __name__ == "__main__":
    run_benchmark()
