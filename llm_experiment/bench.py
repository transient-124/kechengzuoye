"""Throughput benchmark: measures tokens/s and peak memory for several micro-batch sizes.

Example:
    python bench.py --steps 20 --micro-batches 16 32 64
"""

import argparse
import json
from pathlib import Path

import torch

import train as train_mod

BASE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--micro-batches", nargs="*", type=int, default=[16, 32, 64])
    p.add_argument("--batch-tokens", type=int, default=262144)
    p.add_argument("--vram-fraction", type=float, default=0.5)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--results-dir", default=None)
    a = p.parse_args()

    if a.results_dir:
        train_mod.set_results_dir(a.results_dir)
    main_cfg = json.loads((BASE / "configs" / "main.json").read_text(encoding="utf-8"))
    results = []
    for mb in a.micro_batches:
        rid = f"bench_mb{mb}"
        over = {
            "run_id": rid, "group": "bench", "method": "muon_std",
            "micro_batch": mb, "batch_tokens": a.batch_tokens,
            "total_tokens": a.steps * a.batch_tokens,
            "eval_every": 0, "eval_at_start": False, "nuclear_every": 0, "attn_every": 0,
            "print_every": 0, "seed": 0,
            "vram_fraction": a.vram_fraction, "threads": a.threads,
            "bench_eval": True, "bench_eval_tokens": 131072,
            "lr_muon": 0.02, "lr_sgd": 0.01, "wd": 0.1, "momentum": 0.95,
            "ns_steps": 5, "rms_scale": 0.2,
        }
        cfg = train_mod.make_config(over)
        try:
            s = train_mod.train(cfg, verbose=False)
            grad_accum = a.batch_tokens // (mb * cfg["model"]["n_positions"])
            row = {
                "micro_batch": mb, "micro_tokens": mb * cfg["model"]["n_positions"],
                "grad_accum": grad_accum, "steps": a.steps, "status": s.get("status"),
                "sec_per_step": s["train_time"] / max(s.get("steps_done", 0), 1),
                "ms_per_micro_step": 1000.0 * s["train_time"] / max(s.get("steps_done", 0), 1) / grad_accum,
                "tokens_per_sec": s.get("throughput_train", 0.0),
                "peak_mem_allocated_mb": s.get("peak_mem_allocated_mb"),
                "peak_mem_reserved_mb": s.get("peak_mem_reserved_mb"),
                "eval_tokens_per_sec": (s.get("eval_bench") or {}).get("tokens_per_sec"),
                "final_val_loss": s.get("final_val_loss"),
            }
        except Exception as e:
            row = {"micro_batch": mb, "status": "error", "error": repr(e)}
            torch.cuda.empty_cache()
        results.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    out_dir = train_mod.RESULTS_DIR / "bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "bench.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[bench] saved {out}", flush=True)


if __name__ == "__main__":
    main()
