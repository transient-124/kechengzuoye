"""实验一：玩具矩阵回归上的 Muon 与基线对比。

问题：min_W (1/2) ||A W B - C||_F^2，W in R^{m x m}
构造：A = U_a diag(s) V_a^T，B = U_b diag(s) V_b^T，s = logspace(0, -log10(kappa), m)，
      C = A W* B，整体缩放使 ||C||_F = sqrt(2)，W_0 = 0。
于是 f(W_0) - f* = 1，f* = 0，L = ||A||_2^2 ||B||_2^2 = 1，r = m，
Muon 理论步长 eta = sqrt(2/(m T))，理论界 (1/T) sum ||G_t||_* <= sqrt(2 m / T)。

用法：
    python experiment.py tune --workers 20    # 搜索 GD / 动量 SGD 学习率
    python experiment.py run  --workers 20    # 运行全部方法
    python experiment.py all  --workers 20    # 依次执行
    python analyze.py                         # 汇总表格与图
"""
import os

# 必须在导入 numpy 之前限制 BLAS 线程（每个进程单线程，靠多进程并行）
for _var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import argparse
import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from muon import newton_schulz, polar_exact

RESULTS_DIR = Path(__file__).resolve().parent / 'results'

M_LIST = [32, 128]
KAPPAS = [10, 100, 1000]
SEEDS = [0, 1, 2]

# T 网格：m=32 到 6400；m=128 单步 SVD 更贵，取到 3200
T_GRID = {
    32: [200, 400, 800, 1600, 3200, 6400],
    128: [100, 200, 400, 800, 1600, 3200],
}
TAIL_MIN_T = 800  # 尾部斜率拟合使用 T >= 800 的点

MUON_MU = 0.95
NS_STEPS = [1, 2, 3, 5, 8]
MU_GRID = [0.9, 0.95, 0.99]
LR_GRID = {
    'gd': [0.01, 0.03, 0.1, 0.3, 0.6, 1.0, 1.5, 1.9],
    'msgd_hb': [0.01, 0.03, 0.1, 0.3, 0.6, 1.0, 1.5, 2.0],
    'msgd_nag': [0.01, 0.03, 0.1, 0.3, 0.6, 0.9, 1.0, 1.05],
}

BASELINE_METHODS = ['gd', 'msgd_hb', 'msgd_nag']
MUON_METHODS = ['muon_exact_nomom', 'muon_exact'] + [f'muon_ns{k}' for k in NS_STEPS]
METHODS = BASELINE_METHODS + MUON_METHODS

METHOD_LABELS = {
    'gd': 'GD（调参）',
    'msgd_hb': '动量 SGD（重球，调参）',
    'msgd_nag': 'Nesterov 动量 SGD（调参）',
    'muon_exact_nomom': 'Muon 精确（无动量）',
    'muon_exact': 'Muon 精确（动量 0.95）',
    'muon_ns1': 'Muon NS-1',
    'muon_ns2': 'Muon NS-2',
    'muon_ns3': 'Muon NS-3',
    'muon_ns5': 'Muon NS-5',
    'muon_ns8': 'Muon NS-8',
}


def _f(x):
    """把数值转换为有限 float 或 None（用于 JSON 序列化）。"""
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def sanitize(obj):
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return _f(obj)
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def make_problem(m, kappa, seed):
    """构造问题实例，返回 A, B, C, W*。"""
    rng = np.random.default_rng(seed)

    def rand_orth(n):
        Q, R = np.linalg.qr(rng.standard_normal((n, n)))
        return Q * np.sign(np.diag(R))

    s = np.logspace(0.0, -np.log10(kappa), m)
    A = (rand_orth(m) * s) @ rand_orth(m).T
    B = (rand_orth(m) * s) @ rand_orth(m).T
    Wstar = rng.standard_normal((m, m))
    C = A @ Wstar @ B
    scale = np.sqrt(2.0) / np.linalg.norm(C)
    C *= scale
    Wstar *= scale
    return A, B, C, Wstar


def run_single(m, kappa, T, method, seed, lr=None, mu=0.0, record_traj=False):
    """运行单个配置，返回汇总指标与（可选）轨迹检查点。"""
    t_start = time.time()
    A, B, C, _ = make_problem(m, kappa, seed)
    At, Bt = A.T, B.T
    eta = float(np.sqrt(2.0 / (m * T))) if method.startswith('muon') else None

    W = np.zeros((m, m), dtype=np.float64)
    vel = np.zeros((m, m), dtype=np.float64)
    err_every = 5 if m <= 32 else 20
    ckpts = {p for p in (2 ** j for j in range(30)) if p < T}
    ckpts.add(T)

    traj = []
    nuc_sum = 0.0
    fro_sum = 0.0
    rms_sum = 0.0
    ns_err_sum = 0.0
    ns_err_max = 0.0
    ns_err_last = None
    n_err = 0
    last_rms = None
    finite = True
    T_done = 0

    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        for t in range(T):
            try:
                R = A @ W @ B - C
                f_t = 0.5 * float(np.sum(R * R))
                G = At @ R @ Bt
                if method == 'muon_exact_nomom':
                    U, S, Vt = np.linalg.svd(G, full_matrices=False)
                    nuc_t = float(S.sum())
                    fro_t = float(np.sqrt(np.sum(S * S)))
                    O_nomom = U @ Vt
                else:
                    sv = np.linalg.svd(G, compute_uv=False)
                    nuc_t = float(sv.sum())
                    fro_t = float(np.sqrt(np.sum(sv * sv)))
                    O_nomom = None
                if not (np.isfinite(nuc_t) and np.isfinite(f_t) and np.isfinite(fro_t)):
                    finite = False
                    break

                # 轨迹检查点：t 步更新后的状态 W_t（此时梯度为 G_t）
                if record_traj and t > 0 and t in ckpts:
                    traj.append(dict(
                        t=t, avg_nuc_cum=_f(nuc_sum / t), avg_fro_cum=_f(fro_sum / t),
                        grad_nuc=_f(nuc_t), grad_fro=_f(fro_t), f_gap=_f(f_t),
                        rms_cum=_f(rms_sum / t), rms_last=_f(last_rms),
                        ns_err_cum=_f(ns_err_sum / n_err) if n_err > 0 else None,
                        ns_err_last=_f(ns_err_last),
                    ))

                if method == 'muon_exact_nomom':
                    upd = eta * O_nomom
                elif method == 'gd':
                    upd = float(lr) * G
                else:
                    vel = mu * vel + G
                    if method == 'msgd_hb':
                        upd = float(lr) * vel
                    elif method == 'msgd_nag':
                        upd = float(lr) * (G + mu * vel)
                    elif method == 'muon_exact':
                        O = polar_exact(vel)
                        upd = eta * O
                    else:
                        k = int(method.replace('muon_ns', ''))
                        O = newton_schulz(vel, k)
                        if t % err_every == 0:
                            Oe = polar_exact(vel)
                            den = np.linalg.norm(Oe)
                            err = float(np.linalg.norm(O - Oe) / den) if den > 0 else 0.0
                            if np.isfinite(err):
                                ns_err_sum += err
                                ns_err_max = max(ns_err_max, err)
                                ns_err_last = err
                                n_err += 1
                        upd = eta * O

                rms_t = float(np.sqrt(np.mean(upd * upd)))
                if not (np.isfinite(rms_t) and np.isfinite(upd).all()):
                    finite = False
                    break
                W = W - upd
                nuc_sum += nuc_t
                fro_sum += fro_t
                rms_sum += rms_t
                last_rms = rms_t
                T_done = t + 1
                if not np.isfinite(W).all() or np.max(np.abs(W)) > 1e100:
                    finite = False
                    break
            except (np.linalg.LinAlgError, FloatingPointError, ValueError):
                finite = False
                break

        final_f = None
        final_grad_nuc = None
        final_grad_fro = None
        if finite:
            try:
                R = A @ W @ B - C
                final_f = 0.5 * float(np.sum(R * R))
                Gf = At @ R @ Bt
                svf = np.linalg.svd(Gf, compute_uv=False)
                final_grad_nuc = float(svf.sum())
                final_grad_fro = float(np.sqrt(np.sum(svf * svf)))
                if not (np.isfinite(final_f) and np.isfinite(final_grad_nuc)
                        and np.isfinite(final_grad_fro)):
                    finite = False
                elif record_traj:
                    traj.append(dict(
                        t=T, avg_nuc_cum=_f(nuc_sum / T), avg_fro_cum=_f(fro_sum / T),
                        grad_nuc=_f(final_grad_nuc), grad_fro=_f(final_grad_fro),
                        f_gap=_f(final_f), rms_cum=_f(rms_sum / T), rms_last=_f(last_rms),
                        ns_err_cum=_f(ns_err_sum / n_err) if n_err > 0 else None,
                        ns_err_last=_f(ns_err_last),
                    ))
            except (np.linalg.LinAlgError, FloatingPointError, ValueError):
                finite = False

    kind = 'run' if record_traj else 'tune'
    base = dict(
        kind=kind, m=m, kappa=kappa, seed=seed, method=method, T=T,
        lr=_f(lr), mu=_f(mu), eta=_f(eta), T_done=T_done, finite=bool(finite),
        elapsed_sec=_f(time.time() - t_start), trajectory=traj,
    )
    if not finite:
        base.update(dict(
            avg_nuc=None, avg_fro=None, final_f=None, final_gap=None,
            final_grad_nuc=None, final_grad_fro=None, update_rms=None,
            ns_err_mean=None, ns_err_max=None, ns_err_last=None, n_err_samples=n_err,
        ))
        return base
    base.update(dict(
        avg_nuc=_f(nuc_sum / T), avg_fro=_f(fro_sum / T),
        final_f=_f(final_f), final_gap=_f(final_f),
        final_grad_nuc=_f(final_grad_nuc), final_grad_fro=_f(final_grad_fro),
        update_rms=_f(rms_sum / T),
        ns_err_mean=_f(ns_err_sum / n_err) if n_err > 0 else None,
        ns_err_max=_f(ns_err_max) if n_err > 0 else None,
        ns_err_last=_f(ns_err_last), n_err_samples=n_err,
    ))
    return base


def run_job(job):
    return run_single(
        m=job['m'], kappa=job['kappa'], T=job['T'], method=job['method'],
        seed=job['seed'], lr=job.get('lr'), mu=job.get('mu', 0.0),
        record_traj=(job['kind'] == 'run'),
    )


def build_tuning_jobs():
    jobs = []
    for m in M_LIST:
        T = max(T_GRID[m])
        for kappa in KAPPAS:
            for seed in SEEDS:
                for method in BASELINE_METHODS:
                    mus = [0.0] if method == 'gd' else MU_GRID
                    for mu in mus:
                        for lr in LR_GRID[method]:
                            jobs.append(dict(kind='tune', m=m, kappa=kappa, seed=seed,
                                             method=method, T=T, lr=lr, mu=mu))
    return jobs


def build_main_jobs(selected):
    jobs = []
    for m in M_LIST:
        for kappa in KAPPAS:
            for seed in SEEDS:
                for method in METHODS:
                    for T in T_GRID[m]:
                        if method == 'gd':
                            sel = selected[f'{m}_{kappa}_gd']
                            lr, mu = sel['lr'], 0.0
                        elif method in ('msgd_hb', 'msgd_nag'):
                            sel = selected[f'{m}_{kappa}_{method}']
                            lr, mu = sel['lr'], sel['mu']
                        elif method == 'muon_exact_nomom':
                            lr, mu = None, 0.0
                        else:
                            lr, mu = None, MUON_MU
                        jobs.append(dict(kind='run', m=m, kappa=kappa, seed=seed,
                                         method=method, T=T, lr=lr, mu=mu))
    return jobs


def job_key(j):
    def norm(x):
        return None if x is None else round(float(x), 8)
    return (j['m'], j['kappa'], j['seed'], j['method'], j['T'], norm(j.get('lr')), norm(j.get('mu')))


def select_hyperparams(tuning_records):
    """选择基线超参：主规则按 T_max 的平均核范数（主指标）最小；
    同时记录按最终损失最小选择的配置作对照。"""
    groups = defaultdict(list)
    for r in tuning_records:
        groups[(r['m'], r['kappa'], r['method'])].append(r)
    selected = {}
    for (m, kappa, method), recs in sorted(groups.items()):
        by_cfg = defaultdict(list)
        for r in recs:
            by_cfg[(r['lr'], r['mu'])].append(r)
        rows = []
        for (lr, mu), rs in by_cfg.items():
            fs = [r['final_f'] for r in rs]
            nucs = [r['avg_nuc'] for r in rs]
            finite_all = (len(rs) == len(SEEDS)
                          and all(f is not None for f in fs)
                          and all(v is not None for v in nucs))
            mean_f = float(np.mean(fs)) if finite_all else float('inf')
            mean_nuc = float(np.mean(nucs)) if finite_all else float('inf')
            rows.append(dict(lr=float(lr), mu=float(mu), mean_final_f=mean_f,
                             mean_avg_nuc=mean_nuc, n_seeds=len(rs)))
        valid = [r for r in rows if np.isfinite(r['mean_final_f']) and np.isfinite(r['mean_avg_nuc'])]
        if not valid:
            best = dict(lr=LR_GRID[method][0], mu=0.0, mean_final_f=None, mean_avg_nuc=None)
            fbest = dict(best)
            note = 'all_failed'
            median_f = median_nuc = best_f = None
        else:
            # 主选择：最小化 T_max 处的平均核范数；平局按最终损失、再按 lr/mu 从小到大
            best = sorted(valid, key=lambda r: (r['mean_avg_nuc'], r['mean_final_f'],
                                                r['lr'], r['mu']))[0]
            # 对照：最小化 T_max 处的最终损失
            fbest = sorted(valid, key=lambda r: (r['mean_final_f'], r['mean_avg_nuc'],
                                                 r['lr'], r['mu']))[0]
            note = 'min_mean_avg_nuc'
            median_f = float(np.median([r['mean_final_f'] for r in valid]))
            median_nuc = float(np.median([r['mean_avg_nuc'] for r in valid]))
            best_f = min(r['mean_final_f'] for r in valid)
        selected[f'{m}_{kappa}_{method}'] = dict(
            m=m, kappa=kappa, method=method,
            lr=_f(best['lr']), mu=_f(best['mu']),
            mean_final_f=_f(best['mean_final_f']),
            mean_avg_nuc=_f(best['mean_avg_nuc']),
            median_final_f_across_configs=_f(median_f),
            median_avg_nuc_across_configs=_f(median_nuc),
            best_final_f_across_configs=_f(best_f),
            f_selected_lr=_f(fbest['lr']), f_selected_mu=_f(fbest['mu']),
            f_selected_mean_final_f=_f(fbest['mean_final_f']),
            f_selected_mean_avg_nuc=_f(fbest['mean_avg_nuc']),
            n_configs=len(rows), n_finite_configs=len(valid), note=note,
        )
    return selected


def save_selected(selected):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / 'selected_hyperparams.json', 'w', encoding='utf-8') as f:
        json.dump(sanitize(selected), f, ensure_ascii=False, indent=2)
    import pandas as pd
    df = pd.DataFrame(list(selected.values()))
    df.to_csv(RESULTS_DIR / 'selected_hyperparams.csv', index=False, encoding='utf-8-sig')
    return df


def read_jsonl(path):
    recs = []
    if not Path(path).exists():
        return recs
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return recs


def run_phase(phase, workers):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if phase == 'tune':
        out_path = RESULTS_DIR / 'tuning.jsonl'
        jobs = build_tuning_jobs()
    elif phase == 'run':
        sel_path = RESULTS_DIR / 'selected_hyperparams.json'
        if not sel_path.exists():
            raise SystemExit('缺少 selected_hyperparams.json，请先运行 tune 阶段')
        with open(sel_path, encoding='utf-8') as f:
            selected = json.load(f)
        out_path = RESULTS_DIR / 'runs.jsonl'
        jobs = build_main_jobs(selected)
    else:
        raise ValueError(phase)

    done = set()
    if out_path.exists():
        for rec in read_jsonl(out_path):
            try:
                done.add(job_key(rec))
            except (KeyError, TypeError):
                pass
    pending = [j for j in jobs if job_key(j) not in done]
    print(f'[{phase}] total={len(jobs)} done={len(done)} pending={len(pending)} workers={workers}', flush=True)
    if not pending:
        return
    t0 = time.time()
    n_done = 0
    with open(out_path, 'a', encoding='utf-8') as fout:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = {ex.submit(run_job, j): j for j in pending}
            for fut in as_completed(futures):
                j = futures[fut]
                try:
                    res = fut.result()
                except Exception as e:  # 保留失败配置日志
                    res = dict(kind=j['kind'], m=j['m'], kappa=j['kappa'], seed=j['seed'],
                               method=j['method'], T=j['T'], lr=j.get('lr'), mu=j.get('mu'),
                               finite=False, error=repr(e), trajectory=[])
                fout.write(json.dumps(sanitize(res), ensure_ascii=False, allow_nan=False) + '\n')
                fout.flush()
                n_done += 1
                if n_done % 50 == 0 or n_done == len(pending):
                    el = time.time() - t0
                    print(f'[{phase}] {n_done}/{len(pending)} elapsed {el:.1f}s '
                          f'({el / n_done:.2f}s/job)', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['tune', 'select', 'run', 'all'])
    parser.add_argument('--workers', type=int, default=20)
    args = parser.parse_args()
    if args.phase in ('tune', 'all'):
        run_phase('tune', args.workers)
    if args.phase in ('tune', 'select', 'all'):
        recs = read_jsonl(RESULTS_DIR / 'tuning.jsonl')
        selected = select_hyperparams(recs)
        df = save_selected(selected)
        print('已保存 selected_hyperparams.csv：')
        print(df.to_string(index=False), flush=True)
    if args.phase in ('run', 'all'):
        run_phase('run', args.workers)


if __name__ == '__main__':
    main()
