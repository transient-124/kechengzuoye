"""Single training run for experiment 2 (small-scale LM pretraining, Muon variants vs momentum SGD).

All runs share:
  - fixed tokenizer and fixed sequential data order (same token stream for every method/seed);
  - GPT-2 style decoder-only model (configs/model_small.json, 10-30M tier);
  - BF16 autocast + SDPA; no AdamW anywhere;
  - Muon for 2D hidden weights, momentum SGD for embeddings / head / norms / biases.
"""

import argparse
import gc
import json
import math
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data import TokenStream, evaluate_loss, load_meta, DATA_DIR
from model import GPT, ModelConfig, count_params, param_groups
from muon import Muon, MomentumSGD

BASE = Path(__file__).resolve().parent
CONFIG_DIR = BASE / "configs"
RESULTS_DIR = BASE / "results"
LOG_DIR = RESULTS_DIR / "logs"
SUMM_DIR = RESULTS_DIR / "summaries"

METHODS = ["muon_std", "muon_nowd", "muon_ns1", "muon_ns3", "sgd", "muon_all2d"]


def set_results_dir(path):
    global RESULTS_DIR, LOG_DIR, SUMM_DIR
    RESULTS_DIR = Path(path)
    LOG_DIR = RESULTS_DIR / "logs"
    SUMM_DIR = RESULTS_DIR / "summaries"


def load_model_config():
    p = CONFIG_DIR / "model_small.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return ModelConfig().to_dict()


def default_train_config():
    return {
        "run_id": "debug",
        "group": "debug",
        "method": "muon_std",
        "model": load_model_config(),
        "lr_muon": 0.02,
        "lr_sgd": 0.01,
        "momentum": 0.95,
        "sgd_momentum": 0.9,
        "wd": 0.1,
        "ns_steps": 5,
        "rms_scale": 0.2,
        "batch_tokens": 262144,
        "micro_batch": 32,
        "total_tokens": 200_000_000,
        "eval_tokens": 524288,
        "eval_batch": 32,
        "eval_every": 100,
        "eval_at_start": True,
        "log_every": 1,
        "nuclear_every": 50,
        "attn_every": 50,
        "print_every": 50,
        "seed": 0,
        "vram_fraction": 0.5,
        "threads": 16,
        "train_bin": "data/train.bin",
        "val_bin": "data/val.bin",
        "bench_eval": False,
    }


def make_config(overrides=None):
    cfg = default_train_config()
    if overrides:
        cfg.update(overrides)
    return cfg


def build_optimizers(model, cfg):
    """Returns (opt_list, muon_opt, sgd_opt, muon_params, sgd_params, info)."""
    method = cfg["method"]
    if method == "sgd":
        sgd_params = [p for p in model.parameters() if p.requires_grad]
        sgd_opt = MomentumSGD(sgd_params, lr=cfg["lr_sgd"], momentum=cfg["momentum"],
                              weight_decay=0.0)
        info = {"params_muon": 0, "params_sgd": sum(p.numel() for p in sgd_params),
                "n_muon_matrices": 0, "wd_effective": 0.0, "ns_steps_effective": 0,
                "lr_muon_effective": 0.0}
        return [sgd_opt], None, sgd_opt, [], sgd_params, info

    mode = "all2d" if method == "muon_all2d" else "hidden"
    muon_params, sgd_params = param_groups(model, mode)
    wd = 0.0 if method == "muon_nowd" else float(cfg["wd"])
    if method == "muon_ns1":
        ns = 1
    elif method == "muon_ns3":
        ns = 3
    else:
        ns = int(cfg["ns_steps"])
    muon_opt = Muon(muon_params, lr=cfg["lr_muon"], momentum=cfg["momentum"],
                    weight_decay=wd, ns_steps=ns, rms_scale=cfg["rms_scale"])
    opts = [muon_opt]
    sgd_opt = None
    if sgd_params:
        sgd_opt = MomentumSGD(sgd_params, lr=cfg["lr_sgd"], momentum=cfg["sgd_momentum"],
                              weight_decay=0.0)
        opts.append(sgd_opt)
    info = {
        "params_muon": sum(p.numel() for p in muon_params),
        "params_sgd": sum(p.numel() for p in sgd_params),
        "n_muon_matrices": len(muon_params),
        "wd_effective": wd,
        "ns_steps_effective": ns,
        "lr_muon_effective": float(cfg["lr_muon"]),
    }
    return opts, muon_opt, sgd_opt, muon_params, sgd_params, info


@torch.no_grad()
def grad_nuclear_stats(params):
    """Mean / max nuclear norm (sum of singular values) of the given 2D gradients."""
    vals = []
    for p in params:
        if p.grad is None:
            continue
        g = p.grad.detach().float()
        if not torch.isfinite(g).all():
            return float("nan"), float("nan")
        vals.append(torch.linalg.svdvals(g).sum().item())
    if not vals:
        return 0.0, 0.0
    return sum(vals) / len(vals), max(vals)


@torch.no_grad()
def global_grad_norm(model):
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            g = p.grad.detach().float()
            if not torch.isfinite(g).all():
                return float("nan")
            total += g.pow(2).sum().item()
    return math.sqrt(total)


@torch.no_grad()
def diag_max_attn_logit(model, x_diag):
    model.eval()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        model(x_diag, record_attn=True)
    v = float(model.last_max_attn_logit)
    per_layer = [float(z) for z in (model.last_layer_max_logits or [])]
    model.train()
    return v, per_layer


def train(cfg, verbose=True):
    run_id = cfg["run_id"]
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    SUMM_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{run_id}.jsonl"
    summ_path = SUMM_DIR / f"{run_id}.json"

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.cuda.set_per_process_memory_fraction(float(cfg["vram_fraction"]), 0)
    torch.set_num_threads(int(cfg["threads"]))

    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    meta = load_meta()
    mcfg = ModelConfig.from_dict(cfg["model"])
    if mcfg.vocab_size != meta["vocab_size"]:
        raise ValueError(f"model vocab_size {mcfg.vocab_size} != data vocab_size {meta['vocab_size']}")
    seq_len = mcfg.n_positions

    steps = int(cfg["total_tokens"]) // int(cfg["batch_tokens"])
    if steps < 1:
        raise ValueError("total_tokens < batch_tokens")
    micro_tokens = int(cfg["micro_batch"]) * seq_len
    if int(cfg["batch_tokens"]) % micro_tokens != 0:
        raise ValueError(f"batch_tokens {cfg['batch_tokens']} not divisible by micro_batch*seq_len {micro_tokens}")
    grad_accum = int(cfg["batch_tokens"]) // micro_tokens
    total_tokens = steps * int(cfg["batch_tokens"])

    train_bin = BASE / cfg["train_bin"]
    val_bin = BASE / cfg["val_bin"]
    stream = TokenStream(train_bin, seq_len)
    if len(stream) < total_tokens + 1:
        raise ValueError(f"train.bin has {len(stream)} tokens, need {total_tokens + 1}")

    model = GPT(mcfg).cuda()
    total_params, _ = count_params(model)
    opts, muon_opt, sgd_opt, muon_params, sgd_params, opt_info = build_optimizers(model, cfg)

    # 2D matrices whose gradient nuclear norm is monitored (hidden matrices; or all 2D).
    nuclear_mode = "all2d" if cfg["method"] == "muon_all2d" else "hidden"
    nuclear_params, _ = param_groups(model, nuclear_mode)

    # Fixed diagnostic batch for max attention logit.
    val_arr = np.memmap(str(val_bin), dtype=np.uint16, mode="r")
    diag_batch = min(8, int(cfg["eval_batch"]))
    chunk = np.asarray(val_arr[0:diag_batch * seq_len + 1], dtype=np.int64)
    x_diag = torch.from_numpy(chunk[:-1].reshape(diag_batch, seq_len)).cuda()

    torch.cuda.reset_peak_memory_stats()
    log_f = open(log_path, "w", encoding="utf-8")

    def write_event(ev):
        log_f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        log_f.flush()

    evals = []
    t_start = time.perf_counter()
    eval_time_total = 0.0
    eval_every = int(cfg["eval_every"])
    eval_steps = set(range(eval_every, steps + 1, eval_every)) if eval_every > 0 else set()
    eval_steps.add(steps)

    def do_eval(step, tokens):
        nonlocal eval_time_total
        te = time.perf_counter()
        vl = evaluate_loss(model, val_bin, seq_len, int(cfg["eval_batch"]),
                           int(cfg["eval_tokens"]), device="cuda")
        dt = time.perf_counter() - te
        eval_time_total += dt
        train_t = time.perf_counter() - t_start - eval_time_total
        ev = {"type": "eval", "step": step, "tokens": tokens, "val_loss": float(vl),
              "wall_time": time.perf_counter() - t_start, "train_time": train_t,
              "tokens_per_sec": tokens / train_t if train_t > 0 else 0.0,
              "peak_mem_mb": torch.cuda.max_memory_allocated() / 2**20}
        evals.append(ev)
        write_event(ev)
        if verbose:
            print(f"[{run_id}] eval step {step} tokens {tokens} val_loss {vl:.4f} "
                  f"({ev['train_time']:.1f}s, {ev['tokens_per_sec']:.0f} tok/s)", flush=True)
        return vl

    if verbose:
        print(f"[{run_id}] method={cfg['method']} params={total_params} "
              f"muon={opt_info['params_muon']} sgd={opt_info['params_sgd']} "
              f"steps={steps} batch_tokens={cfg['batch_tokens']} grad_accum={grad_accum} "
              f"micro_batch={cfg['micro_batch']} ns={opt_info['ns_steps_effective']} "
              f"wd={opt_info['wd_effective']} rms={cfg['rms_scale']} "
              f"lr_muon={cfg['lr_muon']} lr_sgd={cfg['lr_sgd']} mu={cfg['momentum']}", flush=True)

    if cfg.get("eval_at_start", True):
        do_eval(0, 0)

    tokens = 0
    status = "ok"
    last_step_metrics = {}
    final_val_loss = evals[-1]["val_loss"] if evals else None
    try:
        for step in range(1, steps + 1):
            for opt in opts:
                opt.zero_grad(set_to_none=True)
            loss_acc = 0.0
            for _ in range(grad_accum):
                x, y = stream.next_batch(int(cfg["micro_batch"]))
                x = x.cuda(non_blocking=True)
                y = y.cuda(non_blocking=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(x)
                loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1))
                (loss / grad_accum).backward()
                loss_acc += loss.item()
            train_loss = loss_acc / grad_accum
            tokens += int(cfg["batch_tokens"])

            gn = global_grad_norm(model)
            if not (math.isfinite(train_loss) and math.isfinite(gn)):
                status = "diverged"
                ev = {"type": "diverged", "step": step, "tokens": tokens,
                      "loss": train_loss if math.isfinite(train_loss) else None,
                      "grad_norm": gn if math.isfinite(gn) else None,
                      "wall_time": time.perf_counter() - t_start}
                write_event(ev)
                if verbose:
                    print(f"[{run_id}] DIVERGED at step {step} (loss={train_loss}, grad_norm={gn})", flush=True)
                break

            g_nuc_mean = g_nuc_max = None
            if int(cfg["nuclear_every"]) > 0 and (step % int(cfg["nuclear_every"]) == 0 or step == 1):
                g_nuc_mean, g_nuc_max = grad_nuclear_stats(nuclear_params)

            for opt in opts:
                opt.step()

            muon_stats = muon_opt.last_stats if muon_opt is not None else {"update_rms": 0.0, "update_rms_max": 0.0, "overflow": 0}
            sgd_stats = sgd_opt.last_stats if sgd_opt is not None else {"update_rms": 0.0, "update_rms_max": 0.0, "overflow": 0}

            attn_max = None
            attn_layers = None
            if int(cfg["attn_every"]) > 0 and (step % int(cfg["attn_every"]) == 0 or step == 1):
                attn_max, attn_layers = diag_max_attn_logit(model, x_diag)

            now = time.perf_counter()
            train_t = now - t_start - eval_time_total
            ev = {
                "type": "step", "step": step, "tokens": tokens, "loss": float(train_loss),
                "grad_norm": float(gn),
                "grad_nuclear_mean": g_nuc_mean, "grad_nuclear_max": g_nuc_max,
                "update_rms_muon": float(muon_stats["update_rms"]),
                "update_rms_muon_max": float(muon_stats["update_rms_max"]),
                "update_rms_sgd": float(sgd_stats["update_rms"]),
                "overflow_muon": int(muon_stats["overflow"]),
                "overflow_sgd": int(sgd_stats["overflow"]),
                "max_attn_logit": attn_max, "max_attn_logit_layers": attn_layers,
                "lr_muon": float(cfg["lr_muon"]), "lr_sgd": float(cfg["lr_sgd"]),
                "wall_time": now - t_start, "train_time": train_t,
                "tokens_per_sec": tokens / train_t if train_t > 0 else 0.0,
                "peak_mem_mb": torch.cuda.max_memory_allocated() / 2**20,
            }
            last_step_metrics = ev
            write_event(ev)

            if verbose and int(cfg["print_every"]) > 0 and (step % int(cfg["print_every"]) == 0 or step == steps):
                print(f"[{run_id}] step {step}/{steps} tok {tokens/1e6:.1f}M loss {train_loss:.4f} "
                      f"gn {gn:.3f} urms_m {muon_stats['update_rms']:.4g} urms_s {sgd_stats['update_rms']:.4g} "
                      f"{ev['tokens_per_sec']:.0f} tok/s mem {ev['peak_mem_mb']:.0f}MB", flush=True)

            if step in eval_steps:
                final_val_loss = do_eval(step, tokens)

            if cfg.get("stop_after_steps") and step >= int(cfg["stop_after_steps"]):
                break
    except Exception:
        status = "error"
        err = traceback.format_exc()
        write_event({"type": "error", "error": err})
        log_f.close()
        summary = {"run_id": run_id, "group": cfg.get("group"), "status": status, "error": err,
                   "config": cfg, "total_params": total_params}
        summ_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        raise
    finally:
        pass

    wall_total = time.perf_counter() - t_start
    train_t_total = wall_total - eval_time_total
    peak_alloc = torch.cuda.max_memory_allocated() / 2**20
    peak_reserved = torch.cuda.max_memory_reserved() / 2**20

    summary = {
        "run_id": run_id,
        "group": cfg.get("group"),
        "status": status,
        "config": cfg,
        "total_params": total_params,
        "opt_info": opt_info,
        "steps": steps,
        "steps_done": last_step_metrics.get("step", 0),
        "tokens": tokens,
        "train_time": train_t_total,
        "eval_time": eval_time_total,
        "wall_time": wall_total,
        "throughput_train": tokens / train_t_total if train_t_total > 0 else 0.0,
        "throughput_total": tokens / wall_total if wall_total > 0 else 0.0,
        "peak_mem_allocated_mb": peak_alloc,
        "peak_mem_reserved_mb": peak_reserved,
        "final_val_loss": final_val_loss,
        "best_val_loss": min((e["val_loss"] for e in evals), default=None),
        "evals": evals,
        "last_step": last_step_metrics,
    }

    if status == "ok" and cfg.get("bench_eval"):
        te = time.perf_counter()
        vl = evaluate_loss(model, val_bin, seq_len, int(cfg["eval_batch"]),
                           int(cfg.get("bench_eval_tokens", 131072)), device="cuda")
        dt = time.perf_counter() - te
        summary["eval_bench"] = {"tokens": int(cfg.get("bench_eval_tokens", 131072)),
                                 "seconds": dt, "tokens_per_sec": int(cfg.get("bench_eval_tokens", 131072)) / dt,
                                 "val_loss": vl}

    summ_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    log_f.close()

    if verbose:
        print(f"[{run_id}] DONE status={status} tokens={tokens} final_val={final_val_loss} "
              f"train_time={train_t_total:.1f}s throughput={summary['throughput_train']:.0f} tok/s "
              f"peak_mem={peak_alloc:.0f}MB", flush=True)

    del model, opts, muon_opt, sgd_opt, stream
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", default="debug")
    p.add_argument("--group", default="debug")
    p.add_argument("--method", default="muon_std", choices=METHODS)
    p.add_argument("--lr-muon", type=float, default=0.02)
    p.add_argument("--lr-sgd", type=float, default=0.01)
    p.add_argument("--momentum", type=float, default=0.95)
    p.add_argument("--sgd-momentum", type=float, default=0.9)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--ns-steps", type=int, default=5)
    p.add_argument("--rms-scale", type=float, default=0.2)
    p.add_argument("--tokens", type=int, default=200_000_000)
    p.add_argument("--batch-tokens", type=int, default=262144)
    p.add_argument("--micro-batch", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-tokens", type=int, default=524288)
    p.add_argument("--eval-batch", type=int, default=32)
    p.add_argument("--no-eval-start", action="store_true")
    p.add_argument("--nuclear-every", type=int, default=50)
    p.add_argument("--attn-every", type=int, default=50)
    p.add_argument("--print-every", type=int, default=50)
    p.add_argument("--vram-fraction", type=float, default=0.5)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--results-dir", default=None)
    return p.parse_args()


if __name__ == "__main__":
    a = _parse_args()
    if a.results_dir:
        set_results_dir(a.results_dir)
    overrides = {
        "run_id": a.run_id, "group": a.group, "method": a.method,
        "lr_muon": a.lr_muon, "lr_sgd": a.lr_sgd, "momentum": a.momentum,
        "sgd_momentum": a.sgd_momentum, "wd": a.wd, "ns_steps": a.ns_steps,
        "rms_scale": a.rms_scale, "total_tokens": a.tokens, "batch_tokens": a.batch_tokens,
        "micro_batch": a.micro_batch, "seed": a.seed, "eval_every": a.eval_every,
        "eval_tokens": a.eval_tokens, "eval_batch": a.eval_batch,
        "eval_at_start": not a.no_eval_start, "nuclear_every": a.nuclear_every,
        "attn_every": a.attn_every, "print_every": a.print_every,
        "vram_fraction": a.vram_fraction, "threads": a.threads,
    }
    train(make_config(overrides), verbose=True)
