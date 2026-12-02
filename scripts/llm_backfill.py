"""Overnight backfill: summarize + score earlier quarters with an OpenRouter model, newest first, until the
budget runs out.

For each year (default 2024, then 2023) it builds the pipeline dataset if missing (WRDS pull via doit), then
for each quarter Q4 -> Q1: summarizes the calls (newest first), then scores the summaries. Before every step
it asks OpenRouter how much this key can still spend, so it stops cleanly and every summary gets scored.

Run from the repo root (resumable: rerun the same command after a crash or Ctrl+C):
  uv run python scripts/llm_backfill.py                        # 2024, then 2023, keep $0.50 unspent
  uv run python scripts/llm_backfill.py --years 2024 --reserve 2
  uv run python scripts/llm_backfill.py --dry-run              # show what is left and what would run

Log: data/processed/llm_backfill.log (also printed).
"""
import argparse, os, subprocess, sys, time
from datetime import datetime
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llm_based_earnings_surprise_ntam.pipeline.config import load_config, paths  # noqa: E402

LOG = ROOT / "data" / "processed" / "llm_backfill.log"
M = "llm_based_earnings_surprise_ntam.llm"
QUARTERS = [("Q4", "10-01", "12-31"), ("Q3", "07-01", "09-30"), ("Q2", "04-01", "06-30"), ("Q1", "01-01", "03-31")]


def log(msg):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def api_key():
    key = os.environ.get("OPENROUTER_API_KEY")
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text().splitlines():
            if line.strip().startswith("OPENROUTER_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        raise SystemExit("OPENROUTER_API_KEY not found in .env")
    return key


def remaining():
    """Dollars this key can still spend: the smaller of its own limit and the account's credit balance."""
    h = {"Authorization": f"Bearer {api_key()}"}
    for attempt in range(5):
        try:
            k = httpx.get("https://openrouter.ai/api/v1/key", headers=h, timeout=30).json()["data"]
            c = httpx.get("https://openrouter.ai/api/v1/credits", headers=h, timeout=30).json()["data"]
            left = [c["total_credits"] - c["total_usage"]]
            if k.get("limit_remaining") is not None:
                left.append(k["limit_remaining"])
            return min(left)
        except Exception as e:
            log(f"could not read balance ({e}); retrying")
            time.sleep(30 * (attempt + 1))
    raise SystemExit("could not read the OpenRouter balance; stopping to be safe")


def run(cmd, env=None):
    log("RUN " + " ".join(cmd))
    with LOG.open("a", encoding="utf-8") as f:
        p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            print(line, end="", flush=True)
            f.write(line)
        return p.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", default=[2024, 2023], help="years to backfill, in this order")
    ap.add_argument("--model", default="google/gemini-2.5-flash-lite")
    ap.add_argument("--reserve", type=float, default=0.5, help="dollars to leave unspent")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    log(f"=== backfill {args.years} with {args.model}; ${remaining():.2f} available, keeping ${args.reserve:.2f}")
    py = sys.executable
    for year in args.years:
        start, end = f"{year}-01-01", f"{year}-12-31"
        final = Path(paths(load_config(start=start, end=end))["final"])
        if not final.exists():
            log(f"{year}: building the dataset (WRDS pull; can take a while)")
            if args.dry_run or run([py, "-m", "doit", f"start={start}", f"end={end}"]) != 0 or not final.exists():
                log(f"{year}: dataset not built; stopping" + (" (dry run)" if args.dry_run else ""))
                return
        env = {**os.environ, "LLM_START": start, "LLM_END": end, "PYTHONIOENCODING": "utf-8"}
        for q, a, b in QUARTERS:
            dates = ["--date-from", f"{year}-{a}", "--date-to", f"{year}-{b}", "--newest-first"]
            common = ["--backend", "openrouter", "--model", args.model, *dates]
            # scoring costs ~5% of summarizing: hold 8% back so every summary of this quarter can be scored
            budget = remaining() - args.reserve
            if budget <= 0.05:
                log(f"budget used up before {year} {q}; done")
                return
            log(f"{year} {q}: summarize (up to ${budget * 0.92:.2f})")
            if not args.dry_run:
                run([py, "-m", f"{M}.llm_summarize", *common, "--max-cost", f"{budget * 0.92:.2f}"], env)
            budget = remaining() - args.reserve
            log(f"{year} {q}: score summaries (up to ${max(budget, 0):.2f})")
            if not args.dry_run and budget > 0.01:
                run([py, "-m", f"{M}.llm_score", *common, "--source", "summary", "--max-cost", f"{budget:.2f}"], env)
            if not args.dry_run and remaining() - args.reserve < 1.0:   # this quarter used the last of it
                log(f"budget used up during {year} {q}; done")
                return
    log(f"=== finished all years; ${remaining():.2f} left")


if __name__ == "__main__":
    main()
