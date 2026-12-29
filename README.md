# Muon 优化器：算法、收敛性结果与预训练仿真

课程作业（优化与博弈）配套仓库。论文题目：《Muon 优化器：算法、收敛性结果与预训练仿真》。

## 目录结构

```
paper/            论文源码与编译产物
  main.tex        主文件（XeLaTeX 编译，ctexart）
  sections/       各章节源码（引言、算法、收敛性、证明、仿真、结论、附录）
  figures/        论文插图（由 make_figures.py 从实验结果重绘）
  make_figures.py 插图重绘脚本
  main.pdf        编译好的论文
  refs.bib        参考文献
toy_experiment/   实验一：合成矩阵回归（验证收敛定理 O(1/√T) 斜率）
  muon.py         精确极分解、Newton–Schulz 迭代
  experiment.py   问题构造与调参/主实验（支持断点续跑）
  analyze.py      斜率拟合、汇总表与图
  results/        全部实验记录（1008 次调参 + 1080 次主实验）
llm_experiment/   实验二：10.79M 参数 GPT-2 风格模型预训练对比
  muon.py         Muon 优化器（NS 迭代）与动量 SGD
  model.py        GPT-2 风格 decoder-only 模型与参数分组
  data.py         TinyStories 下载、16k BPE 分词器、预分词
  train.py        单次训练（BF16 autocast + SDPA、梯度累积）
  sweep.py        调参、主实验、消融（断点续跑）
  bench.py        吞吐与显存基准
  analyze.py      汇总表与图
  configs/        模型与实验配置
  results/        全部实验记录（72 次调参 + 主实验与消融，逐步日志）
课程作业大纲.docx 课程作业大纲
课程大作业.pptx    课程汇报幻灯片
```

## 复现说明

完整步骤见论文附录（`paper/main.tex` 附录 C“代码与复现说明”），要点如下。

**环境**：Windows，Python 3.9.13；实验二需 CUDA GPU（实测 RTX 4060 Laptop 8GB，PyTorch 2.5.1+cu124）；实验一只需 NumPy/Pandas/Matplotlib。

```bash
# 实验一（矩阵回归，CPU 即可）
cd toy_experiment
python experiment.py all --workers 20
python analyze.py

# 实验二（语言模型预训练，需 GPU）
cd llm_experiment
python -m pip install torch==2.5.1+cu124 --index-url https://download.pytorch.org/whl/cu124
python -m pip install tokenizers pyarrow tqdm huggingface_hub safetensors
python data.py --shards 3 --train-tokens 300000000 --val-tokens 2000000   # 生成数据（仓库未附带）
python sweep.py all
python analyze.py
```

**数据说明**：训练数据为 TinyStories（公开数据集），由 `llm_experiment/data.py` 自动下载与预处理，因体积较大（约 1.3GB）未随仓库分发；分词器与预分词流均由该脚本按固定顺序生成，全流程不做 shuffle，结果可复现。

**结果核对**：实验一的关键数值见 `toy_experiment/results/tables.md`；实验二的关键数值见 `llm_experiment/results/tables.md`、`tuning_selected.json`。论文插图可用 `python paper/make_figures.py` 从上述结果文件重绘。

**注意**：`paper/` 下的编译中间产物（`.aux`、`.log` 等）与本地备份目录未入库；重新编译论文需 XeLaTeX + BibTeX（`xelatex → bibtex → xelatex ×2`）。