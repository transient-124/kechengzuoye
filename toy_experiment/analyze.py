"""实验一结果分析：汇总斜率、NS 误差、调参结果，输出 CSV / Markdown 表格与图。"""
import os

for _var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

from experiment import (
    M_LIST, KAPPAS, SEEDS, T_GRID, TAIL_MIN_T, NS_STEPS, METHODS, METHOD_LABELS,
    MUON_METHODS, BASELINE_METHODS, RESULTS_DIR, read_jsonl,
)

FIG_DIR = RESULTS_DIR / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 110
plt.rcParams['savefig.dpi'] = 180
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.25
plt.rcParams['grid.linestyle'] = '--'
plt.rcParams['legend.fontsize'] = 9

MUON_STYLE = {
    'muon_exact_nomom': dict(color='black', marker='o', linestyle='-', label='Muon 精确（无动量）'),
    'muon_exact': dict(color='#1f77b4', marker='s', linestyle='-', label='Muon 精确（动量 0.95）'),
    'muon_ns8': dict(color='#2ca02c', marker='^', linestyle='--', label='Muon NS-8'),
    'muon_ns5': dict(color='#17becf', marker='v', linestyle='--', label='Muon NS-5'),
    'muon_ns3': dict(color='#ff7f0e', marker='D', linestyle='-.', label='Muon NS-3'),
    'muon_ns2': dict(color='#d62728', marker='P', linestyle='-.', label='Muon NS-2'),
    'muon_ns1': dict(color='#9467bd', marker='X', linestyle=':', label='Muon NS-1'),
}
BASE_STYLE = {
    'gd': dict(color='#7f7f7f', marker='o', linestyle='-', label='GD（调参）'),
    'msgd_hb': dict(color='#8c564b', marker='s', linestyle='-', label='动量 SGD（重球，调参）'),
    'msgd_nag': dict(color='#e377c2', marker='^', linestyle='-', label='Nesterov 动量 SGD（调参）'),
    'muon_exact_nomom': MUON_STYLE['muon_exact_nomom'],
    'muon_exact': MUON_STYLE['muon_exact'],
    'muon_ns5': MUON_STYLE['muon_ns5'],
}
BOUND_STYLE = dict(color='0.35', linestyle='--', linewidth=1.3, label=r'理论上界 $\sqrt{2m/T}$')


def load_runs():
    recs = read_jsonl(RESULTS_DIR / 'runs.jsonl')
    rows, traj_rows = [], []
    for r in recs:
        r = dict(r)
        traj = r.pop('trajectory', []) or []
        rows.append(r)
        for tr in traj:
            row = dict(m=r['m'], kappa=r['kappa'], seed=r['seed'], method=r['method'], T=r['T'])
            row.update(tr)
            traj_rows.append(row)
    df = pd.DataFrame(rows)
    tdf = pd.DataFrame(traj_rows)
    return df, tdf


def fit_loglog(Ts, ys):
    x = np.log(np.asarray(Ts, dtype=float))
    y = np.log(np.asarray(ys, dtype=float))
    slope, intercept = np.polyfit(x, y, 1)
    yhat = slope * x + intercept
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return float(slope), r2


def compute_slopes(df):
    rows = []
    for (m, kappa, method, seed), g in df.groupby(['m', 'kappa', 'method', 'seed']):
        g = g.sort_values('T')
        if len(g) < 2:
            continue
        ys = g['avg_nuc'].values.astype(float)
        if not np.all(np.isfinite(ys)) or np.any(ys <= 0):
            continue
        sl_all, r2_all = fit_loglog(g['T'].values, ys)
        tail = g[g['T'] >= TAIL_MIN_T]
        if len(tail) >= 2:
            sl_tail, r2_tail = fit_loglog(tail['T'].values, tail['avg_nuc'].values)
        else:
            sl_tail, r2_tail = np.nan, np.nan
        rows.append(dict(m=int(m), kappa=int(kappa), method=method, seed=int(seed),
                         slope_all=sl_all, r2_all=r2_all, slope_tail=sl_tail, r2_tail=r2_tail))
    return pd.DataFrame(rows)


def _ms(v):
    v = pd.Series(v).dropna().astype(float).values
    if len(v) == 0:
        return np.nan, np.nan
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)


def build_summary(df):
    slopes = compute_slopes(df)
    tmax_map = {m: max(T_GRID[m]) for m in M_LIST}
    dmax = df[df['T'] == df['m'].map(tmax_map)].copy()
    dmax['bound'] = np.sqrt(2.0 * dmax['m'] / dmax['T'])
    dmax['bound_ratio'] = dmax['avg_nuc'] / dmax['bound']
    rows = []
    for m in M_LIST:
        for kappa in KAPPAS:
            for method in METHODS:
                sg = slopes[(slopes.m == m) & (slopes.kappa == kappa) & (slopes.method == method)]
                dg = dmax[(dmax.m == m) & (dmax.kappa == kappa) & (dmax.method == method)]
                if len(sg) == 0 or len(dg) == 0:
                    continue
                sa_m, sa_s = _ms(sg['slope_all'])
                st_m, st_s = _ms(sg['slope_tail'])
                r2_m, _ = _ms(sg['r2_tail'])
                an_m, an_s = _ms(dg['avg_nuc'])
                af_m, af_s = _ms(dg['avg_fro'])
                br_m, br_s = _ms(dg['bound_ratio'])
                fg_m, fg_s = _ms(dg['final_gap'])
                rms_m, rms_s = _ms(dg['update_rms'])
                ne_m, ne_s = _ms(dg['ns_err_mean'])
                nx_m, nx_s = _ms(dg['ns_err_max'])
                rows.append(dict(
                    m=m, kappa=kappa, method=method,
                    slope_all_mean=sa_m, slope_all_std=sa_s,
                    slope_tail_mean=st_m, slope_tail_std=st_s,
                    slope_tail_dev_from_minus_half=st_m + 0.5 if np.isfinite(st_m) else np.nan,
                    r2_tail_mean=r2_m,
                    avg_nuc_Tmax_mean=an_m, avg_nuc_Tmax_std=an_s,
                    avg_fro_Tmax_mean=af_m, avg_fro_Tmax_std=af_s,
                    bound_ratio_Tmax_mean=br_m, bound_ratio_Tmax_std=br_s,
                    final_gap_Tmax_mean=fg_m, final_gap_Tmax_std=fg_s,
                    update_rms_Tmax_mean=rms_m, update_rms_Tmax_std=rms_s,
                    ns_err_mean_Tmax=ne_m, ns_err_mean_Tmax_std=ne_s,
                    ns_err_max_Tmax=nx_m, ns_err_max_Tmax_std=nx_s,
                ))
    return pd.DataFrame(rows), slopes, dmax


def build_ns_table(dmax):
    rows = []
    for m in M_LIST:
        for kappa in KAPPAS:
            for k in NS_STEPS:
                method = f'muon_ns{k}'
                dg = dmax[(dmax.m == m) & (dmax.kappa == kappa) & (dmax.method == method)]
                if len(dg) == 0:
                    continue
                ne_m, ne_s = _ms(dg['ns_err_mean'])
                nx_m, nx_s = _ms(dg['ns_err_max'])
                fg_m, fg_s = _ms(dg['final_gap'])
                rows.append(dict(m=m, kappa=kappa, ns_steps=k, method=method,
                                 ns_err_mean=ne_m, ns_err_std=ne_s,
                                 ns_err_max_mean=nx_m, ns_err_max_std=nx_s,
                                 final_gap_mean=fg_m, final_gap_std=fg_s))
    return pd.DataFrame(rows)


def _fmt_pm(mean, std, nd=3):
    if mean is None or not np.isfinite(mean):
        return '—'
    if std is None or not np.isfinite(std):
        return f'{mean:.{nd}f}'
    return f'{mean:.{nd}f} ± {std:.{nd}f}'


def _fmt_sci(x, nd=3):
    if x is None or not np.isfinite(x):
        return '—'
    return f'{x:.{nd}e}'


def md_table(headers, rows):
    out = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    for r in rows:
        out.append('| ' + ' | '.join(str(x) for x in r) + ' |')
    return '\n'.join(out)


def write_tables(summary, ns_tab, selected_df, df):
    lines = []
    lines.append('# 实验一结果表（自动生成）\n')
    n_total = len(df)
    n_fail = int((~df['finite'].astype(bool)).sum()) if 'finite' in df.columns else 0
    lines.append(f'主实验运行总数：{n_total}，非有限/失败：{n_fail}。'
                 f'每个配置 3 个随机种子，表中数值为均值 ± 标准差（ddof=1）。'
                 f'斜率由 log-log 线性回归得到；尾部斜率使用 T ≥ {TAIL_MIN_T} 的点。\n')

    lines.append('## 1. 基线调参结果\n')
    lines.append('主规则：在相同网格上选择使 T_max 处平均核范数最小的配置（与主指标一致）；'
                 '表 1b 给出按 T_max 最终损失选择的对照配置。\n')
    rows = []
    for _, r in selected_df.sort_values(['m', 'kappa', 'method']).iterrows():
        rows.append([
            int(r['m']), int(r['kappa']), METHOD_LABELS.get(r['method'], r['method']),
            f"{r['lr']:.2f}", f"{r['mu']:.2f}",
            _fmt_sci(r['mean_avg_nuc']), _fmt_sci(r['mean_final_f']),
            _fmt_sci(r['median_avg_nuc_across_configs']),
            _fmt_sci(r['median_final_f_across_configs']),
            f"{int(r['n_finite_configs'])}/{int(r['n_configs'])}",
        ])
    lines.append('### 表 1a：按平均核范数选参（主结果）\n')
    lines.append(md_table(['m', 'κ', '方法', 'lr', '动量', '平均核范数@T_max', '最终损失@T_max',
                           '网格中位数核范数', '网格中位数最终损失', '有限配置/总配置'], rows))
    rows = []
    for _, r in selected_df.sort_values(['m', 'kappa', 'method']).iterrows():
        rows.append([
            int(r['m']), int(r['kappa']), METHOD_LABELS.get(r['method'], r['method']),
            f"{r['f_selected_lr']:.2f}", f"{r['f_selected_mu']:.2f}",
            _fmt_sci(r['f_selected_mean_avg_nuc']), _fmt_sci(r['f_selected_mean_final_f']),
        ])
    lines.append('\n### 表 1b：按最终损失选参（对照）\n')
    lines.append(md_table(['m', 'κ', '方法', 'lr', '动量', '平均核范数@T_max', '最终损失@T_max'], rows))
    lines.append('\n注：GD 固定动量为 0；动量 SGD 与 Nesterov 动量 SGD 在动量 {0.9, 0.95, 0.99} 与各自 lr 网格上搜索；'
                 '每个配置使用 3 个随机种子，共 24（动量方法）或 8（GD）个配置。'
                 '完整网格结果见 `results/tuning.jsonl` 与 `results/selected_hyperparams.csv`。\n')

    for m in M_LIST:
        lines.append(f'## {2 if m == 32 else 3}. 斜率与 T_max 指标（m = {m}，T_max = {max(T_GRID[m])}）\n')
        rows = []
        for _, r in summary[summary.m == m].sort_values(['kappa', 'method'],
                                                       key=lambda s: s.map(
                                                           {**{k: i for i, k in enumerate(KAPPAS)},
                                                            **{k: i for i, k in enumerate(METHODS)}})).iterrows():
            rows.append([
                r['kappa'], METHOD_LABELS.get(r['method'], r['method']),
                _fmt_pm(r['slope_all_mean'], r['slope_all_std']),
                _fmt_pm(r['slope_tail_mean'], r['slope_tail_std']),
                f"{r['r2_tail_mean']:.4f}",
                _fmt_sci(r['avg_nuc_Tmax_mean']),
                f"{r['bound_ratio_Tmax_mean']:.3f}",
                _fmt_sci(r['final_gap_Tmax_mean']),
                _fmt_sci(r['update_rms_Tmax_mean']),
                _fmt_pm(r['ns_err_mean_Tmax'], r['ns_err_mean_Tmax_std']),
            ])
        lines.append(md_table(['κ', '方法', '斜率（全部 T）', f'尾部斜率（T≥{TAIL_MIN_T}）',
                               '尾部 R²', '平均核范数@T_max', '核范数/理论上界', '最终间隙@T_max',
                               '更新 RMS@T_max', 'NS 相对误差@T_max'], rows))
        lines.append('')

    lines.append('## 4. Newton–Schulz 相对误差（T = T_max）\n')
    rows = []
    for _, r in ns_tab.iterrows():
        rows.append([
            int(r['m']), int(r['kappa']), int(r['ns_steps']),
            _fmt_pm(r['ns_err_mean'], r['ns_err_std']),
            _fmt_pm(r['ns_err_max_mean'], r['ns_err_max_std']),
            _fmt_sci(r['final_gap_mean']),
        ])
    lines.append(md_table(['m', 'κ', 'NS 步数 k', '平均相对误差', '轨迹内最大相对误差（均值）', '最终间隙均值'], rows))
    lines.append('\n注：相对误差定义为 ||NS_k(M) - polar(M)||_F / ||polar(M)||_F，'
                 '对轨迹中每 5 步（m=32）或每 20 步（m=128）抽测一次，再对步数取平均；表中为 3 个种子的均值 ± 标准差。\n')

    (RESULTS_DIR / 'tables.md').write_text('\n'.join(lines), encoding='utf-8')
    print('已写入 results/tables.md')


def _agg_curve(df, m, kappa, method, col='avg_nuc'):
    g = df[(df.m == m) & (df.kappa == kappa) & (df.method == method)]
    out = g.groupby('T')[col].agg(['mean', 'std']).reset_index().sort_values('T')
    out['std'] = out['std'].fillna(0.0)
    return out


def _style_axes(ax, m, kappa, Ts):
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xticks(Ts)
    ax.set_xticklabels([str(int(t)) for t in Ts])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(Ts.min() * 0.8, Ts.max() * 1.25)
    ax.set_xlabel('迭代步数 T')
    ax.set_title(f'κ = {kappa}')


def plot_muon_nuc(df, m):
    Ts = np.array(T_GRID[m], dtype=float)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    methods = ['muon_exact_nomom', 'muon_exact', 'muon_ns8', 'muon_ns5',
               'muon_ns3', 'muon_ns2', 'muon_ns1']
    for ax, kappa in zip(axes, KAPPAS):
        for method in methods:
            cur = _agg_curve(df, m, kappa, method)
            st = MUON_STYLE[method]
            ax.errorbar(cur['T'], cur['mean'], yerr=cur['std'], color=st['color'],
                        marker=st['marker'], linestyle=st['linestyle'], markersize=5,
                        linewidth=1.4, capsize=2, elinewidth=0.8, alpha=0.9, label=st['label'])
        ax.plot(Ts, np.sqrt(2.0 * m / Ts), **BOUND_STYLE)
        _style_axes(ax, m, kappa, Ts)
        ax.set_ylabel(r'平均核范数梯度 $\frac{1}{T}\sum_{t=0}^{T-1}\|G_t\|_*$')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False)
    fig.suptitle(f'Muon 各变体的平均核范数梯度（m = {m}，3 种子均值 ± 标准差）', y=0.99)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.86, bottom=0.25, wspace=0.12)
    path = FIG_DIR / f'fig_muon_nuc_m{m}.png'
    fig.savefig(path)
    plt.close(fig)
    print('已保存', path.name)


def plot_baselines(df):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4), sharey=True)
    methods = ['gd', 'msgd_hb', 'msgd_nag', 'muon_exact_nomom', 'muon_exact', 'muon_ns5']
    for i, m in enumerate(M_LIST):
        Ts = np.array(T_GRID[m], dtype=float)
        for j, kappa in enumerate(KAPPAS):
            ax = axes[i, j]
            for method in methods:
                cur = _agg_curve(df, m, kappa, method)
                st = BASE_STYLE.get(method, MUON_STYLE.get(method))
                if st is None:
                    continue
                ax.errorbar(cur['T'], cur['mean'], yerr=cur['std'], color=st['color'],
                            marker=st['marker'], linestyle=st['linestyle'], markersize=4.5,
                            linewidth=1.3, capsize=2, elinewidth=0.7, alpha=0.9, label=st['label'])
            ax.plot(Ts, np.sqrt(2.0 * m / Ts), **BOUND_STYLE)
            _style_axes(ax, m, kappa, Ts)
            if j == 0:
                ax.set_ylabel(f'm = {m}\n' + r'$\frac{1}{T}\sum\|G_t\|_*$')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False)
    fig.suptitle('Muon 与 GD / 动量 SGD 的平均核范数梯度对比（3 种子均值 ± 标准差）', y=0.99)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.92, bottom=0.17, hspace=0.32, wspace=0.08)
    path = FIG_DIR / 'fig_baselines_nuc.png'
    fig.savefig(path)
    plt.close(fig)
    print('已保存', path.name)


def plot_ns_error(ns_tab):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    colors = {10: '#1f77b4', 100: '#ff7f0e', 1000: '#d62728'}
    xpos = np.arange(len(NS_STEPS))
    for ax, m in zip(axes, M_LIST):
        for kappa in KAPPAS:
            sub = ns_tab[(ns_tab.m == m) & (ns_tab.kappa == kappa)].sort_values('ns_steps')
            if len(sub) == 0:
                continue
            ax.errorbar(xpos[:len(sub)], sub['ns_err_mean'], yerr=sub['ns_err_std'],
                        color=colors[kappa], marker='o', linewidth=1.5, capsize=3,
                        label=f'κ = {kappa}')
        ax.set_xticks(xpos)
        ax.set_xticklabels([str(k) for k in NS_STEPS])
        ax.set_xlabel('Newton–Schulz 步数 k')
        ax.set_title(f'm = {m}')
        ax.set_ylim(0.0, 1.02)
    axes[0].set_ylabel('平均相对 NS 误差（相对精确极分解）')
    axes[1].legend(frameon=False, loc='lower left')
    fig.suptitle(f'Newton–Schulz 近似误差随步数与条件数的变化（T = T_max，3 种子均值 ± 标准差）', y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    path = FIG_DIR / 'fig_ns_error.png'
    fig.savefig(path)
    plt.close(fig)
    print('已保存', path.name)


def plot_gap(df):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4))
    methods = ['gd', 'msgd_hb', 'msgd_nag', 'muon_exact_nomom', 'muon_exact', 'muon_ns1', 'muon_ns5']
    for i, m in enumerate(M_LIST):
        Ts = np.array(T_GRID[m], dtype=float)
        for j, kappa in enumerate(KAPPAS):
            ax = axes[i, j]
            for method in methods:
                cur = _agg_curve(df, m, kappa, method, col='final_gap')
                cur = cur[np.isfinite(cur['mean']) & (cur['mean'] > 0)]
                if len(cur) == 0:
                    continue
                st = BASE_STYLE.get(method, MUON_STYLE.get(method))
                if st is None:
                    continue
                ax.errorbar(cur['T'], cur['mean'], yerr=cur['std'], color=st['color'],
                            marker=st['marker'], linestyle=st['linestyle'], markersize=4.5,
                            linewidth=1.3, capsize=2, elinewidth=0.7, alpha=0.9, label=st['label'])
            _style_axes(ax, m, kappa, Ts)
            if j == 0:
                ax.set_ylabel(f'm = {m}\n' + r'$f(W_T)-f^*$')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False)
    fig.suptitle('最终损失间隙 f(W_T) − f*（3 种子均值 ± 标准差）', y=0.99)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.92, bottom=0.17, hspace=0.32, wspace=0.12)
    path = FIG_DIR / 'fig_gap.png'
    fig.savefig(path)
    plt.close(fig)
    print('已保存', path.name)


def plot_rms(df):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=False)
    methods = ['muon_exact_nomom', 'muon_exact', 'muon_ns8', 'muon_ns5',
               'muon_ns3', 'muon_ns2', 'muon_ns1']
    kappa = 100
    for ax, m in zip(axes, M_LIST):
        Ts = np.array(T_GRID[m], dtype=float)
        for method in methods:
            cur = _agg_curve(df, m, kappa, method, col='update_rms')
            st = MUON_STYLE[method]
            ax.plot(cur['T'], cur['mean'], color=st['color'], marker=st['marker'],
                    linestyle=st['linestyle'], markersize=5, linewidth=1.4, label=st['label'])
        ax.plot(Ts, np.sqrt(2.0) / (m * np.sqrt(Ts)), color='0.3', linestyle='--',
                linewidth=1.3, label=r'精确 Muon: $\eta/\sqrt{m}$')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xticks(Ts)
        ax.set_xticklabels([str(int(t)) for t in Ts])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel('迭代步数 T')
        ax.set_ylabel('平均更新 RMS')
        ax.set_title(f'm = {m}（κ = {kappa}）')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False)
    fig.suptitle('Muon 各变体的更新 RMS（3 种子均值）', y=0.99)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.88, bottom=0.28, wspace=0.22)
    path = FIG_DIR / 'fig_update_rms.png'
    fig.savefig(path)
    plt.close(fig)
    print('已保存', path.name)


def main():
    df, tdf = load_runs()
    if len(df) == 0:
        raise SystemExit('runs.jsonl 为空，请先运行 experiment.py run')
    df.to_csv(RESULTS_DIR / 'runs.csv', index=False, encoding='utf-8-sig')
    if len(tdf):
        tdf.to_csv(RESULTS_DIR / 'trajectories.csv', index=False, encoding='utf-8-sig')
    print(f'载入主实验运行 {len(df)} 条，轨迹检查点 {len(tdf)} 行')

    sel_path = RESULTS_DIR / 'selected_hyperparams.csv'
    selected_df = pd.read_csv(sel_path) if sel_path.exists() else pd.DataFrame()

    summary, slopes, dmax = build_summary(df)
    summary.to_csv(RESULTS_DIR / 'slopes_summary.csv', index=False, encoding='utf-8-sig')
    slopes.to_csv(RESULTS_DIR / 'slopes_per_seed.csv', index=False, encoding='utf-8-sig')
    ns_tab = build_ns_table(dmax)
    ns_tab.to_csv(RESULTS_DIR / 'ns_error_summary.csv', index=False, encoding='utf-8-sig')

    write_tables(summary, ns_tab, selected_df, df)

    plot_muon_nuc(df, 32)
    plot_muon_nuc(df, 128)
    plot_baselines(df)
    plot_ns_error(ns_tab)
    plot_gap(df)
    plot_rms(df)
    print('分析完成。')


if __name__ == '__main__':
    main()
