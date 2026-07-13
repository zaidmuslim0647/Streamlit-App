#!/usr/bin/env python3
"""
Benchmark three STT models on Earnings22 using the HF Open ASR Leaderboard framework.

Models:
  1. faster-whisper large-v3 INT8  (compute_type=int8_float16)
  2. faster-whisper large-v3 FP16  (compute_type=float16)
  3. distil-whisper large-v3       (Systran/faster-distil-whisper-large-v3, float16)

Usage:
  python benchmark.py
  python benchmark.py --hf-token YOUR_TOKEN      # if Earnings22 requires login
  python benchmark.py --max-eval-samples 10      # quick smoke test
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/huggingface/open_asr_leaderboard"
REPO_DIR = "open_asr_leaderboard"
DATASET_PATH = "hf-audio/open-asr-leaderboard"
DATASET = "earnings22"
SPLIT = "test"
DEVICE = 0
WARMUP = 5

MODELS = [
    {
        "label": "faster-whisper large-v3 INT8",
        "model_id": "large-v3",
        "compute_type": "int8_float16",
    },
    {
        "label": "faster-whisper large-v3 FP16",
        "model_id": "large-v3",
        "compute_type": "float16",
    },
    {
        "label": "distil-whisper large-v3",
        "model_id": "Systran/faster-distil-whisper-large-v3",
        "compute_type": "float16",
    },
]


def step(n, total, msg):
    print(f"\n[{n}/{total}] {msg}")


def run_cmd(cmd, **kwargs):
    print(f"  + {' '.join(str(c) for c in cmd)}")
    result = subprocess.run(cmd, **kwargs)
    if result.returncode != 0:
        print(f"  ERROR: command exited with code {result.returncode}", file=sys.stderr)
        sys.exit(result.returncode)
    return result


def clone_repo():
    if Path(REPO_DIR).is_dir():
        print(f"  '{REPO_DIR}' already exists, skipping clone.")
    else:
        run_cmd(["git", "clone", REPO_URL, REPO_DIR])


def install_deps():
    req_files = [
        Path(REPO_DIR) / "requirements" / "requirements.txt",
        Path(REPO_DIR) / "requirements" / "requirements_ctranslate2.txt",
    ]
    for req in req_files:
        # Use sys.executable -m pip so we always target the active Python env
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "-r", str(req)])
    # torchcodec breaks audio decoding on this system (missing libnvrtc); uninstall
    # it so datasets falls back to soundfile via ImportError rather than RuntimeError
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchcodec"],
                   capture_output=True)


def patch_run_eval():
    """Inject --compute_type CLI argument into ctranslate2/run_eval.py."""
    script_path = Path(REPO_DIR) / "ctranslate2" / "run_eval.py"
    content = script_path.read_text()

    if "--compute_type" in content:
        print("  run_eval.py already patched, skipping.")
        return

    print("  Patching run_eval.py to support --compute_type...")

    # Swap hardcoded "float16" in WhisperModel constructor
    content = content.replace('compute_type="float16"', "compute_type=args.compute_type", 1)

    # Add --compute_type argument definition just before args = parser.parse_args()
    new_arg_block = (
        '    parser.add_argument(\n'
        '        "--compute_type",\n'
        '        type=str,\n'
        '        default="float16",\n'
        '        help="Compute type for quantization (e.g. float16, int8_float16).",\n'
        '    )\n'
        '    args = parser.parse_args()'
    )
    content = content.replace("    args = parser.parse_args()", new_arg_block, 1)

    script_path.write_text(content)
    print("  Done.")


def run_eval(model, hf_token=None, max_eval_samples=None):
    label = model["label"]
    model_id = model["model_id"]
    compute_type = model["compute_type"]

    sep = "─" * 70
    print(f"\n{sep}")
    print(f"  {label}")
    print(f"  model_id={model_id}  |  compute_type={compute_type}")
    print(f"{sep}\n")

    eval_script = Path(REPO_DIR) / "ctranslate2" / "run_eval.py"

    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(REPO_DIR).resolve()) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONUNBUFFERED"] = "1"
    if hf_token:
        env["HF_TOKEN"] = hf_token

    warmup = 0 if max_eval_samples else WARMUP
    cmd = [
        sys.executable, "-u",
        str(eval_script),
        f"--model_id={model_id}",
        f"--dataset_path={DATASET_PATH}",
        f"--dataset={DATASET}",
        f"--split={SPLIT}",
        f"--device={DEVICE}",
        f"--compute_type={compute_type}",
        f"--warmup_steps={warmup}",
    ]
    if max_eval_samples:
        cmd.append(f"--max_eval_samples={max_eval_samples}")

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        bufsize=1,
    )

    output_lines = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        output_lines.append(line)
    proc.wait()

    full_output = "".join(output_lines)

    if proc.returncode != 0:
        print(f"\n  [WARN] Process exited with code {proc.returncode}")

    # run_eval.py prints: "WER: 12.34 % RTFx: 5.67"
    wer_match = re.search(r"WER:\s+([\d.]+)", full_output)
    rtfx_match = re.search(r"RTFx:\s+([\d.]+)", full_output)

    return {
        "label": label,
        "wer": float(wer_match.group(1)) if wer_match else None,
        "rtfx": float(rtfx_match.group(1)) if rtfx_match else None,
        "exit_code": proc.returncode,
    }


def print_summary(results):
    W = 70
    inner = W - 2  # width between the outer │ chars

    def hline(l="├", m="─", r="┤"):
        print(l + m * inner + r)

    def row(text):
        print("│" + text.ljust(inner) + "│")

    print()
    print("┌" + "─" * inner + "┐")
    row(f"{'BENCHMARK SUMMARY':^{inner}}")
    row(f"{'Dataset: Earnings22 | Split: test | Device: CUDA':^{inner}}")
    hline()
    header = f"  {'Model':<32}  {'WER (%)':>10}  {'RTFx':>10}  "
    row(header)
    hline()
    for r in results:
        wer_str = f"{r['wer']:.2f}" if r["wer"] is not None else "FAILED"
        rtfx_str = f"{r['rtfx']:.2f}" if r["rtfx"] is not None else "N/A"
        row(f"  {r['label']:<32}  {wer_str:>10}  {rtfx_str:>10}  ")
    print("└" + "─" * inner + "┘")
    print()


def check_hf_token_needed(hf_token):
    """
    Quick probe: try importing datasets and checking if Earnings22 is accessible.
    Returns True if a token appears to be needed and none is available.
    """
    try:
        from datasets import load_dataset
        # token=True uses cached HF credentials; explicit token overrides
        token = hf_token if hf_token else True
        ds = load_dataset(
            DATASET_PATH,
            DATASET,
            split=SPLIT,
            streaming=True,
            token=token,
        )
        next(iter(ds))
        return False
    except Exception as e:
        msg = str(e).lower()
        if "401" in msg or "403" in msg or "login" in msg or "token" in msg or "gated" in msg:
            return True
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hf-token", metavar="TOKEN", help="HuggingFace access token (if Earnings22 requires login)")
    parser.add_argument("--max-eval-samples", type=int, default=None, metavar="N",
                        help="Evaluate only first N samples (skips warmup). Useful for smoke-testing.")
    args = parser.parse_args()

    W = 70
    print("┌" + "─" * (W - 2) + "┐")
    print("│" + "HuggingFace Open ASR Leaderboard Benchmark".center(W - 2) + "│")
    print("│" + "Earnings22 (test) | CUDA | 3 models".center(W - 2) + "│")
    print("└" + "─" * (W - 2) + "┘")

    total = 5

    step(1, total, "Cloning open_asr_leaderboard repository...")
    clone_repo()

    step(2, total, "Installing dependencies...")
    install_deps()

    step(3, total, "Patching run_eval.py to support --compute_type...")
    patch_run_eval()

    step(4, total, "Checking Earnings22 dataset access...")
    # Only attempt the check if datasets is already installed
    try:
        needs_token = check_hf_token_needed(args.hf_token)
    except ImportError:
        needs_token = False

    if needs_token and not args.hf_token:
        print()
        print("  Earnings22 requires a HuggingFace login.")
        print("  Re-run with:  python benchmark.py --hf-token YOUR_TOKEN")
        sys.exit(1)
    elif args.hf_token:
        print(f"  Using provided HF token.")
    else:
        print("  Dataset is accessible without a token.")

    step(5, total, "Running evaluations (3 models × Earnings22)...")
    results = [run_eval(m, hf_token=args.hf_token, max_eval_samples=args.max_eval_samples) for m in MODELS]

    print_summary(results)


if __name__ == "__main__":
    main()
