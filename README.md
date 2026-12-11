# GRPO-System-Benchmark

面向受限显存与无 NVLink 双卡环境（如 `2 × NVIDIA Tesla T4, 16GB/卡`）的 **GRPO（Group Relative Policy Optimization）后训练系统瓶颈剖析与吞吐优化基准**。

本项目基于 `Qwen/Qwen2.5-1.5B-Instruct`（LoRA 微调）与 `vLLM` 构建端到端压测闭环，围绕 **Rollout 采样耗时占比、变长序列 Padding 与显存溢出、分离式（Disaggregated）与共置（Colocate）部署权衡** 等核心系统问题进行量化对比与根因定位。

---

## 核心特性

- **单卡隔离与设备绑定计时**：通过 `CUDA_VISIBLE_DEVICES` 子进程隔离与设备绑定的 `CudaStageTimer`（`torch.cuda.Event`），避免异步发射与跨卡事件误用，精确拆解 `rollout`、`train_fwd_bwd`、`train_optimizer`、`lora_weight_sync` 与 `comm_sample_broadcast` 耗时。
- **动态长度分桶与有效 Token 分块 Loss**：支持 `Length Bucketing` + 动态 Token 微批切分，并在 FP32 损失计算前过滤 Padding Token、按块计算 `log_softmax`，规避整词表 FP32 大张量 OOM 与无效计算。
- **双部署模式对比（Disaggregated vs. Colocate）**：支持单卡推理 + 单卡训练分离部署，以及单卡内推理与训练共置部署，并自动完成 LoRA 权重落盘、热加载与实验结果（`JSONL` / `CSV`）结构化落盘。

---

## 可视化对比

![吞吐与显存对比](./assets/grpo_throughput_memory.png)

![各阶段耗时拆解](./assets/grpo_stage_breakdown.png)

![Step 级步时与 Padding 变化](./assets/grpo_step_trace.png)

---

## 环境与硬件说明

- **测试硬件**：双卡 `NVIDIA Tesla T4`（16GB VRAM / 卡，Turing 架构，无 NVLink，PCIe 互联）
- **精度与算子适配**：Turing 架构缺乏原生 `BF16` 硬件支持，策略模型采用 `FP16` 前向 + `GradScaler` + 局部 `FP32` Loss 计算；`vLLM` 侧设置 `dtype="float16"` 与 `enforce_eager=True`。

---

## 快速开始

### 1. 运行单次实验

**分离式基线（Disaggregated）**：
```bash
python train_script.py \
  --model-name Qwen/Qwen2.5-1.5B-Instruct \
  --mode disaggregated \
  --steps 5 \
  --prompt-batch-size 4 \
  --group-size 8 \
  --max-new-tokens 128 \
  --max-tokens-per-microbatch 512 \
  --grad-accum-steps 2 \
  --results-dir ./benchmark_results
```

**开启 Prefix Caching + Group `n` + Length Bucketing**：
```bash
python train_script.py \
  --model-name Qwen/Qwen2.5-1.5B-Instruct \
  --mode disaggregated \
  --steps 5 \
  --prompt-batch-size 4 \
  --group-size 8 \
  --max-new-tokens 128 \
  --max-tokens-per-microbatch 512 \
  --grad-accum-steps 2 \
  --prefix-caching \
  --group-n \
  --length-bucketing \
  --results-dir ./benchmark_results
```

**共置模式（Colocate）**：
```bash
python train_script.py \
  --model-name Qwen/Qwen2.5-1.5B-Instruct \
  --mode colocate \
  --steps 5 \
  --prompt-batch-size 2 \
  --group-size 8 \
  --max-new-tokens 64 \
  --max-tokens-per-microbatch 512 \
  --grad-accum-steps 2 \
  --prefix-caching \
  --group-n \
  --length-bucketing \
  --results-dir ./benchmark_results
```

### 2. 批量运行与汇总报表
```bash
bash run_benchmarks.sh
python summarize_results.py --csv-path ./benchmark_results/all_runs.csv
```

---

## 实测数据与系统剖析

以下为 `Qwen/Qwen2.5-1.5B-Instruct` 在 `2 × T4` 上的实测汇总（含多次对照实验记录）：

| run_tag | mode | gpu | pbs / g / max_new | mb / accum | pre / gn / bkt | throughput (steps/s) | mean_step (s) | peak_mem (MB) | pad_ratio | rollout (ms) | fwd_bwd (ms) | opt (ms) | sync (ms) | comm (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `disaggregated_pbs4_g8_maxnew128_mb512_accum2_pre0_gn0_bkt0` | disaggregated | 1 | 4 / 8 / 128 | 512 / 2 | 0 / 0 / 0 | 0.0608 | 16.4443 | 10578.9 | 0.2371 | 0 | 3358.26 | 41.41 | 3.00 | 12035.09 |
| `disaggregated_pbs4_g8_maxnew128_mb512_accum2_pre0_gn0_bkt0` | disaggregated | 0 | 4 / 8 / 128 | 512 / 2 | 0 / 0 / 0 | 0.0608 | 16.4443 | — | — | 12028.15 | 0 | 0 | 0 | 2.35 |
| `disaggregated_pbs4_g8_maxnew128_mb512_accum2_pre1_gn1_bkt0` | disaggregated | 1 | 4 / 8 / 128 | 512 / 2 | 1 / 1 / 0 | 0.0610 | 16.3970 | 10578.9 | 0.2388 | 0 | 3646.52 | 40.77 | 3.07 | 11825.25 |
| `disaggregated_pbs4_g8_maxnew128_mb512_accum2_pre1_gn1_bkt0` | disaggregated | 0 | 4 / 8 / 128 | 512 / 2 | 1 / 1 / 0 | 0.0610 | 16.3969 | — | — | 11818.86 | 0 | 0 | 0 | 2.36 |
| `disaggregated_pbs4_g8_maxnew128_mb512_accum2_pre1_gn1_bkt1` | disaggregated | 1 | 4 / 8 / 128 | 512 / 2 | 1 / 1 / 1 | 0.0636 | 15.7314 | 4078.8 | 0.0359 | 0 | 372.38 | 15.36 | 3.45 | 11689.45 |
| `disaggregated_pbs4_g8_maxnew128_mb512_accum2_pre1_gn1_bkt1` | disaggregated | 0 | 4 / 8 / 128 | 512 / 2 | 1 / 1 / 1 | 0.0636 | 15.7313 | — | — | 11682.27 | 0 | 0 | 0 | 2.27 |
| `disaggregated_pbs4_g8_maxnew128_mb512_accum2_pre1_gn1_bkt0` (run 2) | disaggregated | 1 | 4 / 8 / 128 | 512 / 2 | 1 / 1 / 0 | 0.0613 | 16.3099 | 10578.9 | 0.2346 | 0 | 3274.04 | 41.64 | 3.16 | 12067.04 |
| `disaggregated_pbs4_g8_maxnew128_mb512_accum2_pre1_gn1_bkt1` (run 2) | disaggregated | 1 | 4 / 8 / 128 | 512 / 2 | 1 / 1 / 1 | 0.0622 | 16.0703 | 4081.5 | 0.0312 | 0 | 372.73 | 14.90 | 3.03 | 11974.37 |
| `disaggregated_pbs4_g8_maxnew128_mb512_accum2_pre1_gn0_bkt0` | disaggregated | 1 | 4 / 8 / 128 | 512 / 2 | 1 / 0 / 0 | 0.0619 | 16.1618 | 10578.9 | 0.2369 | 0 | 3318.39 | 44.93 | 3.12 | 11897.70 |
| `colocate_pbs2_g8_maxnew64_mb512_accum2_pre1_gn1_bkt1` | colocate | 0 | 2 / 8 / 64 | 512 / 2 | 1 / 1 / 1 | 0.1207 | 8.2848 | 4015.5 | 0.0181 | 6082.67 | 386.11 | 24.76 | 356.53 | 0 |
| `colocate_pbs2_g8_maxnew64_mb512_accum2_pre1_gn1_bkt1` | colocate | 1 | 2 / 8 / 64 | 512 / 2 | 1 / 1 / 1 | 0.1207 | 8.2848 | 4020.2 | 0.0147 | 6087.95 | 383.17 | 25.05 | 423.42 | 0 |

> 注：在当前脚本实现中，`peak_mem_mb` 主要记录执行策略模型训练的卡（`disaggregated` 模式下为 `phys_gpu=1`；`colocate` 模式下双卡均参与训练与推理）。

### 关键结论

1. **Rollout 采样是分离式基线的首要瓶颈**：在 `disaggregated` 基线（`pbs=4, g=8, max_new=128`）下，GPU0 采样耗时约 `12.03 s`，占单步 `16.44 s` 的 **73.1%**；端到端吞吐主要受限于 Rollout 阶段，因此仅优化训练前反向对整体步时的边际提升有限（`0.0608 → 0.0622~0.0636 steps/s`）。
2. **Length Bucketing + 有效 Token 分块显著降低训练显存与计算开销**：开启 `length_bucketing` 后，`pad_ratio` 从约 `23.7%` 降至 `3.1% ~ 3.6%`，GPU1 峰值显存从 `10578.9 MB` 降至 `~4080 MB`（**-61.4%**），`train_fwd_bwd` 从 `~3358 ms` 降至 `~372 ms`（**-88.9%**）。
3. **Colocate 与 Disaggregated 的权衡**：在轻负载（`pbs=2, g=8, max_new=64`）下，共置模式将单步耗时降至 `8.2848 s`（吞吐 `0.1207 steps/s`），但受限于单卡显存切分，KV Cache 空间偏小，高并发或长上下文场景更适合分离式或更大显存卡型。

---

## 输出文件说明

运行后会在 `--results-dir` 下生成：
- `step_details.jsonl`：每个 step（跳过 `step=0` 预热步）的耗时、Padding 率与显存记录。
- `all_runs.jsonl` / `all_runs.csv`：每次实验按 `phys_gpu` 汇总的平均指标与各阶段耗时（单位：`ms`）。