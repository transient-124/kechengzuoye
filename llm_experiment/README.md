# 实验二：小规模语言模型预训练（Muon 及其变体 vs 动量 SGD）

本目录对应课程作业大纲 5.3/5.4 节的实验二。全部实验**不使用 AdamW**；Muon 用于 2D 隐藏权重，词嵌入、输出头、LayerNorm、bias 使用带动量的 SGD（单独调学习率）。

## 环境

- Windows，Python 3.9.13
- PyTorch 2.5.1+cu124（CUDA 12.4 wheel；驱动 RTX 4060 Laptop 8GB，驱动版本 621.24）
- 其他依赖见 `requirements.txt`（tokenizers、pyarrow、numpy、matplotlib、huggingface_hub）

安装命令（已在本机执行）：

```bash
python -m pip install torch==2.5.1+cu124 --index-url https://download.pytorch.org/whl/cu124
python -m pip install tokenizers pyarrow tqdm huggingface_hub safetensors
```

## 目录结构

```
muon.py           Newton–Schulz 迭代、Muon 优化器、动量 SGD（不含 AdamW）
model.py          GPT-2 风格 decoder-only 模型与参数分组
data.py           TinyStories 下载、16k BPE 分词器训练、uint16 预分词、TokenStream、验证评估
train.py          单次训练（BF16 autocast + SDPA、梯度累积、指标记录、JSONL 日志与 summary）
sweep.py          调参随机搜索、主对比、消融、断点续跑、状态查看
bench.py          吞吐与显存基准
analyze.py        表 4–5、调参记录、图 2/3/4/6 生成
configs/          model_small.json, tuning.json, main.json, ablations.json
results/          logs/ summaries/ figures/ tuning_selected.json tables.md ...
```

## 数据准备

```bash
python data.py --shards 3 --train-tokens 300000000 --val-tokens 2000000
```

- 数据：TinyStories（`roneneldan/TinyStories`，经 hf-mirror 下载训练集前 3 个 parquet 分片 + 验证集）。
- 分词器：字节级 BPE，词表 16384（含 `<|endoftext|>`），在固定 12 万条故事样本上训练一次后固定。
- 预分词：按分片与行顺序固定顺序写出 `data/train.bin`（uint16，约 3 亿 token）与 `data/val.bin`（200 万 token）；所有方法、所有种子共用同一 token 流，不做 shuffle。
- 元信息：`data/meta.json` 记录词表大小、token 数、分片顺序与 eos id。

## 模型与训练配置

- 小档模型（`configs/model_small.json`）：d=288、6 层、6 头、上下文 256、MLP 4×、词表 16384、绑定嵌入、LayerNorm、GELU(tanh)，约 10.8M 参数（大纲小档 10–30M）。
- 主预算：0.2B tokens；每步 262,144 tokens（1024 条长度 256 序列），micro-batch 32 条序列（8192 tokens），梯度累积 32 次。
- 精度与注意力：BF16 autocast，`F.scaled_dot_product_attention`（因果掩码），优化器与参数为 FP32。
- 优化器：
  - Muon：`M_t = μ M_{t-1} + G_t`，`X_0 = M_t/||M_t||_F`，5 步 Newton–Schulz（BF16，系数 3.4445/−4.7750/2.0315），`γ = rms_scale·√max(m,n)`，解耦权重衰减 `W ← (1−ηλ)W − ηγO`；宽矩阵先转置使 `X X^T` 为小方阵。无 Nesterov。
  - 非 Muon 参数：动量 SGD（动量固定 0.9，`lr_sgd` 单独调）。
  - 仅动量 SGD 基线：全部参数用动量 SGD（无权重衰减，`lr` 与动量参与搜索）。
- 参数分组（`model.param_groups`）：
  - 隐藏层模式：块内 2D 权重（`c_attn.weight`, `c_proj.weight`, `c_fc.weight`, `mlp.c_proj.weight`）进 Muon；`wte`、`wpe`、`ln`、bias 进 SGD。绑定嵌入下 `lm_head.weight` 与 `wte.weight` 是同一张量，归 SGD。
  - 全 2D 模式：所有 2D 参数（含 `wte`/输出头、`wpe`）进 Muon，1D 参数进 SGD。

## 调参协议（公平性）

- 6 组方法各 12 次随机搜索（`configs/tuning.json`，固定随机种子 1234 生成搜索序列），代理预算 20M tokens，初始化种子 0；搜索空间：Muon 方法为 `lr_muon`（对数均匀 0.003–0.05）× `wd`（{0.01,0.05,0.1,0.2}）× 动量（{0.9,0.95,0.99}）× `lr_sgd`（对数均匀 0.003–0.1）；无 wd 组固定 wd=0；NS-1 组固定 NS=1；NS-3 组固定 NS=3；SGD 组为 `lr_sgd`（对数均匀 0.01–1.0）× 动量。
- 每组取代理预算下最终验证损失最低的配置进入主实验，同时在 `results/tuning_selected.json` 与 `results/tuning_trials.md` 中报告全部 12 次结果、最优值与中位数。
- 主实验：每组最优配置 × 3 个初始化种子（0,1,2）× 0.2B tokens；数据顺序固定不变，种子只影响参数初始化。

## 消融协议（`configs/ablations.json`）

以调参选出的 Muon 标准配置为基准，单种子、短预算：

| 消融 | 设置 | 预算 |
|---|---|---|
| NS 步数 × 学习率热图 | NS ∈ {1,2,3,5,8} × lr ∈ 基准 lr × {0.25,0.5,1,2,4} | 每格 20M tokens |
| NS 步数 × 动量（检验 H2） | NS ∈ {1,3,5}，在各 NS 热图最优 lr 下取动量 {0.9, 0.99}（0.95 已由热图覆盖） | 每次 20M tokens |
| 权重衰减 | wd ∈ {0, 0.01, 0.1} | 每次 50M tokens |
| 更新 RMS 缩放 | rms_scale ∈ {0.1, 0.2, 0.3}（固定 lr，口径变化在正文说明） | 每次 50M tokens |
| 动量 | μ ∈ {0.9, 0.95, 0.99} | 每次 50M tokens |
| batch size | {0.25M, 0.5M, 1M} tokens/步 | 每次 50M tokens |

“混合策略（隐藏层 vs 全 2D）”由主实验中 `muon_std` 与 `muon_all2d` 两组直接给出。

## 指标与记录

- 每步写入 `results/logs/<run_id>.jsonl`：训练损失、全局梯度范数、更新 RMS（Muon / SGD，含最大值与溢出计数）、吞吐、峰值显存；每 50 步抽样记录梯度核范数（隐藏层 2D 权重梯度奇异值之和的均值/最大值）与最大 attention logit（固定 8 条序列诊断前向，手动计算 logits 后取最大）；每 100 步及结束时在固定 524,288 token 验证集前缀上计算验证损失。
- 每次运行结束写 `results/summaries/<run_id>.json`（配置、参数量、最终/最优验证损失、吞吐、峰值显存、评估曲线、状态 ok/diverged/error）。

## 实测基准（2026-12-18，RTX 4060 Laptop 8GB，桌面程序占用约 3.5GB 显存，显存上限 4GB / 16 线程）

| micro-batch（序列数） | 每步耗时 (s) | 吞吐 (tokens/s) | 峰值显存 (MB) | 验证吞吐 (tokens/s) |
|---|---|---|---|---|
| 16（4096 tokens） | 3.02 | 86,906 | 1,557 | 366,586 |
| 32（8192 tokens） | 2.40 | 109,296 | 2,461 | 342,980 |

- 76 步（19.9M tokens）真实检查：验证损失 9.746 → 6.001（10M tokens）→ 5.136（19.9M tokens），耗时 177 s，吞吐 112,814 tokens/s，峰值显存 2,456 MB，状态 ok。
- 按 110k tokens/s 估算全流程（调参 1.20B + 主实验 3.0B + 消融 1.22B ≈ 5.4B tokens）：约 13.6 小时训练 + 约 0.5 小时评估/开销。夜间桌面程序关闭、显存放宽到 6–7GB 后若 micro-batch 64 更快，可先跑 `bench.py` 确认再传 `--micro-batch 64`；若吞吐提升 1.5 倍，总时间约 9–10 小时。
- 数据准备实测：3 个训练分片 + 验证分片下载约 4.3 分钟（hf-mirror 单连接限速，改用 24 路 HTTP Range 并行下载，约 3 MB/s）；分词器训练 5 秒；预分词 300M tokens 约 2 分钟（137 万条故事）；验证集 2M tokens。

## 运行命令

```bash
# 玩具实验（实验一，已完成）
python ../toy_experiment/experiment.py

# 吞吐基准（先校准 tokens/s 与显存）
python bench.py --steps 20 --micro-batches 16 32 64

# 调参（约 72 次 × 20M tokens）
python sweep.py tune

# 主对比（6 方法 × 3 种子 × 0.2B tokens）
python sweep.py main

# 消融
python sweep.py ablate

# 一次跑完 tune -> main -> ablate（自动跳过已完成运行，可断点续跑）
python sweep.py all

# 查看进度
python sweep.py status

# 分析与作图
python analyze.py
```

资源开关：默认 `--vram-fraction 0.5`（约 4GB 显存）与 `--threads 16`；夜间可用更多资源时例如 `python sweep.py all --vram-fraction 0.9 --threads 24`。`sweep.py` 默认启用 Windows `SetThreadExecutionState` 防止系统睡眠（`--no-keep-awake` 可关闭）。所有命令默认 `--resume`：summary 已存在的 run 自动跳过。

## 复现说明

- 随机种子：初始化种子 0/1/2（主实验）；调参代理运行种子 0，搜索序列由 `search_seed=1234` 固定；数据顺序固定，与种子无关。
- 依赖与硬件：见“环境”；不同 GPU/驱动下墙钟时间与吞吐会不同，验证损失曲线（随 tokens）可复现。
- 未做梯度裁剪（大纲允许“必要时”加入；当前超参范围内无发散时保持默认关闭），溢出与失败运行均保留日志并在状态中标记。
