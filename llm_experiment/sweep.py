"""Experiment orchestration: fair random-search tuning, main comparison, ablations.

Usage:
    python sweep.py tune   [--methods ...] [--resume/--no-resume]
    python sweep.py main   [--seeds ...] [--tokens N] [--methods ...]
    python sweep.py ablate [--scale 1.0]
    python sweep.py all
    python sweep.py status

All runs are resumable: a run whose summary JSON already exists is skipped.
Resource flags: --vram-fraction (default 0.5 => ~4GB of 8GB) and --threads (default 16).
"""

import argparse
import contextlib
import gc
import json
import math
import os
import random
import statistics
import time
import traceback
from pathlib import Path

import torch

import train as train_mod

BASE = Path(__file__).resolve().parent
CONFIG_DIR = BASE / "configs"


def load_json(name):
    return json.loads((CONFIG_DIR / name).read_text(encoding="utf-8"))


def read_summary(run_id):
    p = train_mod.SUMM_DIR / f"{run_id}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def is_done(run_id):
    s = read_summary(run_id)
    return bool(s and s.get("status") in ("ok", "diverged"))


def run_one(cfg):
    try:
        return train_mod.train(cfg, verbose=True)
    except Exception as e:
        err = traceback.format_exc()
        print(f"[{cfg['run_id']}] ERROR: {e}", flush=True)
        print(err, flush=True)
        summary = {"run_id": cfg["run_id"], "group": cfg.get("group"),
                   "status": "error", "error": err, "config": cfg}
        train_mod.SUMM_DIR.mkdir(parents=True, exist_ok=True)
        (train_mod.SUMM_DIR / f"{cfg['run_id']}.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        gc.collect()
        torch.cuda.empty_cache()
        return summary


def make_run_cfg(args, main, *, run_id, group, method, overrides=None,
                 total_tokens=None, seed=0, eval_every=0, eval_at_start=False,
                 nuclear_every=0, attn_every=0, print_every=50, batch_tokens=None):
    over = {
        "run_id": run_id,
        "group": group,
        "method": method,
        "model": load_json("model_small.json"),
        "batch_tokens": batch_tokens if batch_tokens is not None else main["batch_tokens"],
        "micro_batch": main["micro_batch"],
        "eval_tokens": main["eval_tokens"],
        "eval_batch": main["eval_batch"],
        "vram_fraction": args.vram_fraction if args.vram_fraction is not None else main["vram_fraction"],
        "threads": args.threads if args.threads is not None else main["threads"],
        "total_tokens": total_tokens if total_tokens is not None else main["tokens"],
        "seed": seed,
        "eval_every": eval_every,
        "eval_at_start": eval_at_start,
        "nuclear_every": nuclear_every,
        "attn_every": attn_every,
        "print_every": print_every,
    }
    if getattr(args, "micro_batch", None):
        over["micro_batch"] = int(args.micro_batch)
    if getattr(args, "eval_tokens", None):
        over["eval_tokens"] = int(args.eval_tokens)
    if overrides:
        over.update(overrides)
    cfg = train_mod.make_config(over)
    if method == "muon_nowd":
        cfg["wd"] = 0.0
    if method == "muon_ns1":
        cfg["ns_steps"] = 1
    if method == "muon_ns3":
        cfg["ns_steps"] = 3
    return cfg


def sample_trial(space, rng):
    out = {}
    for k, spec in space.items():
        if spec["dist"] == "loguniform":
            out[k] = round(math.exp(rng.uniform(math.log(spec["low"]), math.log(spec["high"]))), 6)
        elif spec["dist"] == "choice":
            out[k] = rng.choice(spec["values"])
        else:
            raise ValueError(f"unknown dist {spec['dist']}")
    return out


def generate_trials(tuning, method, method_index):
    rng = random.Random(int(tuning["search_seed"]) + 1000 * method_index)
    return [sample_trial(tuning["spaces"][method], rng) for _ in range(int(tuning["trials"]))]


# ---------------------------------------------------------------- tuning

def select_method(method, trials, tuning):
    rows = []
    for i, tr in enumerate(trials):
        rid = f"tune_{method}_t{i:02d}"
        s = read_summary(rid)
        vl = s.get("final_val_loss") if s else None
        status = s.get("status") if s else "missing"
        rows.append({"run_id": rid, "trial": i, "params": tr, "status": status,
                     "val_loss": vl, "throughput": s.get("throughput_train") if s else None})
    ok = [r for r in rows if r["status"] == "ok" and r["val_loss"] is not None and math.isfinite(r["val_loss"])]
    n_div = sum(1 for r in rows if r["status"] == "diverged")
    n_err = sum(1 for r in rows if r["status"] == "error")
    n_missing = sum(1 for r in rows if r["status"] == "missing")
    entry = {
        "method": method,
        "proxy_tokens": int(tuning["proxy_tokens"]),
        "n_trials": len(rows),
        "n_ok": len(ok),
        "n_diverged": n_div,
        "n_error": n_err,
        "n_missing": n_missing,
        "trials": rows,
    }
    if ok:
        best_row = min(ok, key=lambda r: r["val_loss"])
        vals = [r["val_loss"] for r in ok]
        best = dict(best_row["params"])
        if method == "sgd":
            best = {"lr_sgd": best["lr_sgd"], "momentum": best["momentum"],
                    "sgd_momentum": 0.0, "wd": 0.0, "ns_steps": 0,
                    "rms_scale": 0.0, "lr_muon": 0.0}
        else:
            best.setdefault("sgd_momentum", 0.9)
            best.setdefault("rms_scale", 0.2)
            best.setdefault("ns_steps", 5)
            best.setdefault("wd", 0.0)
            if method == "muon_ns1":
                best["ns_steps"] = 1
            if method == "muon_ns3":
                best["ns_steps"] = 3
            if method == "muon_nowd":
                best["wd"] = 0.0
        entry.update({
            "best": best,
            "best_val_loss": best_row["val_loss"],
            "best_run_id": best_row["run_id"],
            "median_val_loss": statistics.median(vals),
            "min_val_loss": min(vals),
            "max_val_loss": max(vals),
        })
        print(f"[select] {method}: best {best_row['val_loss']:.4f} ({best_row['run_id']}) "
              f"median {entry['median_val_loss']:.4f} over {len(ok)} ok trials; "
              f"best params={best}", flush=True)
    else:
        print(f"[select] {method}: NO successful trial (diverged={n_div}, error={n_err}, missing={n_missing})", flush=True)
    return entry


def save_selected(selected):
    p = train_mod.RESULTS_DIR / "tuning_selected.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(selected, indent=2, ensure_ascii=False), encoding="utf-8")


def load_selected():
    p = train_mod.RESULTS_DIR / "tuning_selected.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found; run `python sweep.py tune` first")
    return json.loads(p.read_text(encoding="utf-8"))


def cmd_tune(args):
    main = load_json("main.json")
    tuning = load_json("tuning.json")
    if getattr(args, "trials", None):
        tuning["trials"] = int(args.trials)
    if getattr(args, "proxy_tokens", None):
        tuning["proxy_tokens"] = int(args.proxy_tokens)
    if getattr(args, "eval_tokens", None):
        tuning["eval_tokens"] = int(args.eval_tokens)
    methods = args.methods or list(tuning["spaces"].keys())
    selected_path = train_mod.RESULTS_DIR / "tuning_selected.json"
    selected = json.loads(selected_path.read_text(encoding="utf-8")) if selected_path.exists() else {}
    all_methods = list(tuning["spaces"].keys())
    for method in methods:
        idx = all_methods.index(method)
        trials = generate_trials(tuning, method, idx)
        for i, tr in enumerate(trials):
            rid = f"tune_{method}_t{i:02d}"
            if args.resume and is_done(rid):
                continue
            cfg = make_run_cfg(args, main, run_id=rid, group="tuning", method=method,
                               overrides=tr, total_tokens=int(tuning["proxy_tokens"]),
                               seed=int(tuning["seed"]), eval_every=0, eval_at_start=False,
                               nuclear_every=0, attn_every=0, print_every=50)
            cfg["eval_tokens"] = int(tuning.get("eval_tokens", main["eval_tokens"]))
            run_one(cfg)
        selected[method] = select_method(method, trials, tuning)
        save_selected(selected)


# ---------------------------------------------------------------- main comparison

def cmd_main(args):
    main = load_json("main.json")
    selected = load_selected()
    methods = args.methods or main["methods"]
    seeds = args.seeds if args.seeds is not None else main["seeds"]
    tokens = int(args.tokens) if args.tokens else int(main["tokens"])
    missing = [m for m in methods if m not in selected or "best" not in selected[m]]
    if missing:
        raise RuntimeError(f"no selected config for methods {missing}; run tune first")
    for method in methods:
        best = selected[method]["best"]
        for seed in seeds:
            rid = f"main_{method}_s{seed}"
            if args.resume and is_done(rid):
                print(f"[main] skip existing {rid}", flush=True)
                continue
            cfg = make_run_cfg(args, main, run_id=rid, group="main", method=method,
                               overrides=best, total_tokens=tokens, seed=int(seed),
                               eval_every=int(main["eval_every"]), eval_at_start=True,
                               nuclear_every=int(main["nuclear_every"]),
                               attn_every=int(main["attn_every"]), print_every=50)
            run_one(cfg)


# ---------------------------------------------------------------- ablations

def _abl_cfg(args, main, base, *, run_id, overrides, tokens, seed, batch_tokens=None):
    over = dict(base)
    over.update(overrides)
    return make_run_cfg(args, main, run_id=run_id, group="ablation", method="muon_std",
                        overrides=over, total_tokens=tokens, seed=seed,
                        eval_every=0, eval_at_start=False, nuclear_every=0,
                        attn_every=0, print_every=50, batch_tokens=batch_tokens)


def _steps_tokens(spec_tokens, batch_tokens, scale):
    target = max(batch_tokens, int(round(spec_tokens * scale / batch_tokens)) * batch_tokens)
    return target


def cmd_ablate(args):
    main = load_json("main.json")
    abl = load_json("ablations.json")
    selected = load_selected()
    base_method = abl.get("base_method", "muon_std")
    if base_method not in selected or "best" not in selected[base_method]:
        raise RuntimeError(f"no selected config for {base_method}; run tune first")
    base = selected[base_method]["best"]
    scale = float(args.scale)
    bt = int(main["batch_tokens"])
    base_lr = float(base["lr_muon"])

    # 1) NS steps x lr heatmap
    hm = abl["ns_lr_heatmap"]
    hm_tokens = _steps_tokens(hm["tokens"], bt, scale)
    lr_map = {}
    for ns in hm["ns_steps"]:
        for i, fac in enumerate(hm["lr_factors"]):
            rid = f"abl_nslr_ns{ns}_lr{i}"
            lr = round(base_lr * float(fac), 6)
            lr_map[rid] = lr
            if args.resume and is_done(rid):
                continue
            cfg = _abl_cfg(args, main, base, run_id=rid,
                           overrides={"lr_muon": lr, "ns_steps": int(ns)},
                           tokens=hm_tokens, seed=int(hm["seed"]))
            run_one(cfg)

    # best lr per NS (from heatmap), for the momentum check
    best_lr = {}
    for ns in hm["ns_steps"]:
        cand = []
        for i, fac in enumerate(hm["lr_factors"]):
            rid = f"abl_nslr_ns{ns}_lr{i}"
            s = read_summary(rid)
            if s and s.get("status") == "ok" and s.get("final_val_loss") is not None:
                cand.append((s["final_val_loss"], lr_map[rid]))
        if cand:
            best_lr[ns] = min(cand)[1]
        else:
            best_lr[ns] = base_lr
        print(f"[ablate] NS={ns}: best lr={best_lr[ns]} (val={min(cand)[0]:.4f})" if cand
              else f"[ablate] NS={ns}: no ok heatmap cell, fallback lr={base_lr}", flush=True)

    # 2) momentum at best lr per NS (H2)
    nm = abl["ns_momentum"]
    nm_tokens = _steps_tokens(nm["tokens"], bt, scale)
    for ns in nm["ns_steps"]:
        lr = best_lr.get(ns, base_lr)
        for mom in nm["momentum"]:
            rid = f"abl_nsmom_ns{ns}_m{round(float(mom)*100):02d}"
            if args.resume and is_done(rid):
                continue
            cfg = _abl_cfg(args, main, base, run_id=rid,
                           overrides={"lr_muon": lr, "ns_steps": int(ns), "momentum": float(mom)},
                           tokens=nm_tokens, seed=int(nm["seed"]))
            run_one(cfg)

    # 3) simple one-factor sweeps
    specs = [
        ("wd", "wd", "abl_wd", lambda v: str(v).replace(".", "p")),
        ("rms", "rms_scale", "abl_rms", lambda v: str(v).replace(".", "p")),
        ("momentum", "momentum", "abl_mom", lambda v: str(v).replace(".", "p")),
        ("batch", "batch_tokens", "abl_batch", lambda v: f"{int(v)/1e6:.2f}M".replace(".", "p")),
    ]
    for key, field, prefix, fmt in specs:
        if key not in abl:
            continue
        spec = abl[key]
        for v in spec["values"]:
            rid = f"{prefix}_{fmt(v)}"
            if args.resume and is_done(rid):
                continue
            if key == "batch":
                b = int(v)
                tokens = _steps_tokens(spec["tokens"], b, scale)
                cfg = _abl_cfg(args, main, base, run_id=rid,
                               overrides={"batch_tokens": b},
                               tokens=tokens, seed=int(spec["seed"]), batch_tokens=b)
            else:
                tokens = _steps_tokens(spec["tokens"], bt, scale)
                cfg = _abl_cfg(args, main, base, run_id=rid,
                               overrides={field: v},
                               tokens=tokens, seed=int(spec["seed"]))
            run_one(cfg)


# ---------------------------------------------------------------- status / all

def cmd_status(args):
    groups = {}
    if train_mod.SUMM_DIR.exists():
        for p in sorted(train_mod.SUMM_DIR.glob("*.json")):
            try:
                s = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            g = s.get("group", "?")
            st = s.get("status", "?")
            groups.setdefault(g, {}).setdefault(st, 0)
            groups[g][st] += 1
    print("summary counts:", json.dumps(groups, ensure_ascii=False, indent=2), flush=True)
    main = load_json("main.json")
    print("\nmain runs:", flush=True)
    for m in main["methods"]:
        row = []
        for seed in main["seeds"]:
            s = read_summary(f"main_{m}_s{seed}")
            if s is None:
                row.append("missing")
            else:
                vl = s.get("final_val_loss")
                row.append(f"{s.get('status')}:{vl:.4f}" if isinstance(vl, (int, float)) else s.get("status"))
        print(f"  {m:12s} " + "  ".join(row), flush=True)
    print(f"\nresults dir: {train_mod.RESULTS_DIR}", flush=True)


@contextlib.contextmanager
def keep_awake(enabled=True):
    if enabled and os.name == "nt":
        try:
            import ctypes
            ES_CONTINUOUS = 0x80000000
            ES_SYSTEM_REQUIRED = 0x00000001
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        except Exception:
            pass
    try:
        yield
    finally:
        if enabled and os.name == "nt":
            try:
                import ctypes
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            except Exception:
                pass


def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["tune", "main", "ablate", "all", "status"])
    p.add_argument("--methods", nargs="*", default=None)
    p.add_argument("--seeds", nargs="*", type=int, default=None)
    p.add_argument("--tokens", type=int, default=None)
    p.add_argument("--scale", type=float, default=1.0,
                   help="multiplier for ablation token budgets (for quick tests)")
    p.add_argument("--config-dir", default=str(CONFIG_DIR))
    p.add_argument("--trials", type=int, default=None, help="override tuning trials (tests only)")
    p.add_argument("--proxy-tokens", type=int, default=None, help="override tuning proxy budget (tests only)")
    p.add_argument("--eval-tokens", type=int, default=None, help="override validation tokens (tests only)")
    p.add_argument("--micro-batch", type=int, default=None, help="override micro-batch sequences (default from main.json)")
    p.add_argument("--vram-fraction", type=float, default=None)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--results-dir", default=None)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--keep-awake", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


if __name__ == "__main__":
    a = _parse_args()
    CONFIG_DIR = Path(a.config_dir).resolve()
    globals()["CONFIG_DIR"] = CONFIG_DIR
    if a.results_dir:
        train_mod.set_results_dir(a.results_dir)
    print(f"[sweep] command={a.command} time={time.strftime('%Y-%m-%d %H:%M:%S')} "
          f"results={train_mod.RESULTS_DIR} resume={a.resume} "
          f"vram_fraction={a.vram_fraction} threads={a.threads}", flush=True)
    if a.command == "status":
        cmd_status(a)
    else:
        with keep_awake(a.keep_awake):
            if a.command in ("tune", "all"):
                cmd_tune(a)
            if a.command in ("main", "all"):
                cmd_main(a)
            if a.command in ("ablate", "all"):
                cmd_ablate(a)
            cmd_status(a)
    print(f"[sweep] finished {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
