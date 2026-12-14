# NKU SpeculativeDecoding — NLP2026 Course Project (Track B: Demonstration)

团队：**创造性AI**（Team 04）  
成员：邹博闻 (2312251) / 崔迪 (2412439)

**项目主题**：投机解码无损加速自回归大语言模型生成——原理验证、自研实现与系统评测  
（*Speeding Up Autoregressive LLM Generation via Speculative Decoding: Principle, Self-Implementation, and Evaluation*）

---

## 跨平台：Huawei Ascend 910B2（`NpuGraphStepper` 图捕获 & 平台调优）

引擎已移植到华为昇腾 910B2（64GB HBM2e，CANN 8.3.RC1 / `torch_npu 2.6.0.post1`），与 Vanilla 完全同构对称评测。通过二分定位 `create_causal_mask`（H2D 拷贝 `107030`）与 `sdpa`（跨流 `107025`）两个捕获阻碍点，实现手写静态掩码图捕获执行器 `src/specdec/npu_runner.py`（全宽度 `1..K+1` 捕获 + 窗口收紧 640），将小模型草稿吞吐提升 **4.09×**（从 `0.59×` 亏损逆转为 `1.08×` agg / `1.11×` mean 净加速，FP32 下达 `1.51×`），Prompt Lookup 推至 **`67.20 tok/s`**（单条峰值 `118.4 tok/s`）：

| Qwen2.5-7B + 0.5B，30 条 prompt × 128 token，greedy | Vanilla (tok/s) | Prompt Lookup (tok/s) | 0.5B Draft (tok/s) | Lookup 加速 (agg / mean) | 0.5B 加速 (agg / mean) |
|---|---:|---:|---:|---:|---:|
| A. Stock Eager（默认环境，`K=5`） | `20.61` | `30.63` | `12.23` | `1.49×` / `1.63×` | `0.59×` / `0.60×` |
| B. Eager 调优（`TASK_QUEUE_ENABLE=2` + `sdpa`） | `27.96` | `43.57` | `25.24` | `1.56×` / `1.76×` | `0.90×` / `0.91×` |
| **C. `NpuGraphStepper`（全形状捕获 `1..K+1`）** | **`46.30`** | **`65.50`** | **`50.01`** | **`1.42×` / `1.53×`** | **`1.08×` / `1.11×`** |
| **D. `NpuGraphStepper` + 窗口 640 + `K=16`（最终版）** | **`47.26`** | **`67.20`** | **`50.01`** | **`1.42×` / `1.55×`** | **`1.08×` / `1.11×`** |

> 严格 IEEE-754 `FP32` 下，`NpuGraphStepper` 在两种草稿器上均达成 **`12/12`（`100.0%`）逐 token 一致**（且 `0.5B` 以 `1.51×` 反超 Lookup 的 `1.47×`）。完整数据、公平性契约与错误链见 **[`NPU_PORT.md`](NPU_PORT.md)**。

---

## 当前进度

- [x] **Phase 1**：Project Proposal（`proposal/Team04_Proposal.pdf`，ACL 官方模板，2 页）
- [x] **Phase 2**：从零自研投机解码核心引擎 + 7 组严格无损性单元测试（KV-Cache `(L-1)` 回滚不变量、小模型草稿器、N-gram Prompt Lookup 草稿器、`O(1)` 零拷贝 `StaticCache` + CUDA Graph 对称编译加速）
- [x] **Phase 3**：30 条跨三领域（开放写作 / 代码重构 / 文档摘要）完整评测、系统瓶颈诊断与多维消融实验（`K ∈ {1..8}`、温度 `T ∈ {0.0..1.3}`、草稿模型尺寸、跨模型家族 `Qwen3-8B` & `Qwen2.5-7B-Instruct`、30,000 次蒙特卡洛 KL 散度收敛证明、FP32 100% 逐 token 一致性审计）+ 6 组 ACL 论文矢量图表
- [x] **Phase 4**：实时流式高亮交互式 Web Demo（`demo/app.py`，FastAPI + SSE 同屏对比 Vanilla vs. Speculative，逐 token 染色展示草稿命中 / 全命中 Bonus Token / 目标模型修正）
- [x] **Phase 5**：8 页 ACL 官方模板最终报告（`report/Team04_Final_Report.pdf`，含 TikZ 端到端主架构方法图 `fig_method_overview.pdf`、`O(1)` 游标回滚 `StaticCache` + CUDA Graph 内存架构图 `fig_kv_architecture.pdf` 及全套实验图表）

---

## 核心技术架构（100% 自研实现，不依赖 vLLM 或 `model.generate`）

1. **`(L - 1)` KV-Cache 前缀不变量与双模式缓存引擎**（`src/specdec/kv_cache.py`, `src/specdec/static_runner.py`）：
   - 任意时刻已提交序列长度为 `L` 时，Target 与 Draft 的 KV-Cache 严格维护前 `L - 1` 个 token；每轮验证只需单次并行前向输入 `[last_token, d_1, ..., d_m]`，拒绝采样后精确截断至 `L_new - 1`，**全程零前缀重算**。
   - 同时支持动态 `DynamicCache.crop` 与预分配零拷贝 **`StaticModelStepper`（`O(1)` 游标回退 + 固定形状 CUDA Graph 编译）**，彻底消除高带宽 GPU 上 Python 逐层算子调度与 `torch.cat` 内存重分配瓶颈。
2. **双草稿策略**（`src/specdec/drafters.py`）：
   - `SmallModelDrafter`：小参数同词表因果语言模型（`Qwen3-0.6B` / `1.7B`、`Qwen2.5-0.5B-Instruct`）设备端异步流水线连续 `K` 步草稿生成，自动对齐词表 Padding 差异（如 `151936` vs `152064`）。
   - `PromptLookupDrafter`：零额外显存的 N-gram Prompt Lookup 草稿器（从右向左优先匹配最近上下文 `4..2`-gram），并将其形式化为退化点质量分布 $q = \mathbf{e}_d$，使其在随机采样模式下同样满足严格分布无损。
3. **无损并行验证器**（`src/specdec/speculative.py`）：
   - **Greedy 模式**：逐位比对 `argmax`，全命中时额外免费产出第 `K + 1` 个 Bonus Token。
   - **Sampling 模式**：以概率 $\min(1, p(x)/q(x))$ 接受草稿；首次拒绝时严格从**归一化残差分布** $\text{norm}(\max(0, p - q))$ 重采样，数学上保证输出联合分布与自回归基线完全一致。

---

## 实测核心结果摘要（NVIDIA H200 141GB HBM3e, BF16 / FP32）

### 1. 主实验结果（30 条跨领域评测集，`max_new_tokens=192`，`K=5`，对称 `StaticCache` + CUDA Graph）

| 目标模型 | 解码方法 | 总体吞吐 (Mean tok/s) | 代码重构 (tok/s / 加速比) | 文档摘要 (tok/s / 加速比) | 开放写作 (tok/s / 加速比) | 每轮平均产出 (tok/pass) | Target PPL |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-8B** | Vanilla Baseline | `111.24` | `109.90` (`1.00×`) | `111.48` (`1.00×`) | `112.30` (`1.00×`) | `1.00` | `1.145` |
| **Qwen3-8B** | **Prompt Lookup (0B)** | **`162.46` (`1.46×`)** | **`150.86` (`1.37×`)** | **`205.68` (`1.85×`)** | `118.71` (`1.06×`) | `1.37` | `1.143` |
| **Qwen3-8B** | **Qwen3-0.6B Draft** | **`123.45` (`1.11×`)** | `131.30` (`1.20×`) | `142.48` (`1.28×`) | `93.81` (`0.84×`) | `3.61` | `1.139` |
| **Qwen3-8B** | **Qwen3-1.7B Draft** | **`122.59` (`1.10×`)** | `128.26` (`1.17×`) | `139.82` (`1.25×`) | `98.29` (`0.88×`) | **`4.05`** | `1.141` |
| **Qwen2.5-7B** | Vanilla Baseline | `131.57` | `131.07` (`1.00×`) | `132.06` (`1.00×`) | `131.55` (`1.00×`) | `1.00` | `1.175` |
| **Qwen2.5-7B** | **Prompt Lookup (0B)** | **`214.21` (`1.63×`)** | **`223.86` (`1.71×`)** | **`260.90` (`1.98×`)** | `141.63` (`1.08×`) | `1.54` | `1.169` |
| **Qwen2.5-7B** | **Qwen2.5-0.5B Draft** | **`148.56` (`1.13×`)** | **`167.61` (`1.28×`)** | **`164.56` (`1.25×`)** | `112.06` (`0.85×`) | **`3.78`** | `1.170` |

### 2. 关键科学发现与无损性证明
- **严格无损性双重验证**：
  1. **Greedy 精确一致性（`results/fp32_greedy_audit.json`）**：在关闭 TF32 近似的严格 IEEE-754 `FP32` 下，小模型草稿与 Prompt Lookup 在全部测试样本上与 Vanilla 基线达到 **`100.0%`（`12/12`）逐 token 完全一致**，证明引擎回滚逻辑零误差（BF16 下的少量长尾差异完全源于 cuBLAS `seq_len=1` GEMV 与 `seq_len=K+1` GEMM 的 1-ULP 浮点非结合性）。
  2. **Sampling 分布无损性（`results/ablation_kl_lossless.json` & `fig4`）**：30,000 次双步联合分布蒙特卡洛采样下，残差重采样的经验 KL 散度以 $O(1/N)$ 收敛至 **`0.000228`**（小模型）和 **`0.000304`**（点质量 Prompt Lookup），而直接从 $p(x)$ 重采样的有偏对照停滞在 **`0.075132`**（误差大 **330 倍**）。
- **系统瓶颈诊断（`fig5_eager_vs_cudagraph.pdf`）**：在 ~4.8 TB/s HBM3e 的 H200 上，朴素 Eager `DynamicCache` 受限于 28 层草稿模型的 Python 算子调度开销（草稿/目标耗时比 $c \approx 0.69$），吞吐仅 `34.1 tok/s`（`0.76×`）；引入自研 `O(1)` 游标回滚 `StaticCache` + CUDA Graph 后，吞吐跃升 **3.47 倍** 至 `118.6`–`123.5 tok/s`（峰值在 `K = 3` 达 `124.7 tok/s`）。在 1.63 TB/s HBM2e 的昇腾 910B2 上，同样的宿主下发机理（`step_ms ≈ 34.6 + 1.15·Φ`）更为显著，经 `NpuGraphStepper` 图捕获后 `0.5B` 吞吐跃升 **4.09 倍**，双平台相对加速比收敛在 **2%–6%** 以内。

---

## 目录结构

```text
├── src/specdec/              # 自研投机解码核心引擎包 (1,659 LOC)
│   ├── kv_cache.py           # DynamicCache 增量管理与精确回滚
│   ├── static_runner.py      # O(1) 游标回滚 StaticCache + CUDA Graph 编译执行器
│   ├── npu_runner.py         # 昇腾 CANN NpuGraphStepper (绕开 create_causal_mask + 全宽度图捕获)
│   ├── baseline.py           # 对称 KV-Cache 自回归 Vanilla 基线解码器
│   ├── drafters.py           # SmallModelDrafter & PromptLookupDrafter
│   ├── speculative.py        # 并行验证与残差分布拒绝重采样引擎
│   ├── utils.py / types.py   # 概率分布、残差重采样、设备同步与追踪结构
│   └── cli.py                # 命令行对比运行器
├── demo/                     # 交互式流式 Web 演示系统
│   ├── app.py                # FastAPI + SSE 逐 token 实时流式服务
│   └── static/index.html     # 双栏同屏对比与草稿命中染色可视化前端
├── data/eval_prompts.json    # 30 条三领域（写作 / 代码重构 / 文档摘要）评测集
├── experiments/              # 系统评测、消融与绘图脚本
│   ├── run_suite.py          # Eager 态全量基准、KL 蒙特卡洛收敛与无损审计
│   ├── run_compiled_benchmark.py # StaticCache + CUDA Graph 对称编译态全套评测
│   └── plot_results.py       # 生成 6 组 ACL 论文级 PDF/PNG 图表
├── results/                  # 实测 JSON 结果与生成的论文图表 (results/figures/)
├── tests/                    # 7 组无损性与边界条件单元测试
├── scripts/                  # 环境配置、ModelScope 权重拉取与一键评测脚本
├── report/                   # ACL 8 页正文 Final Report 源码与方法图 (Team04_Final_Report.pdf)
│   ├── main.tex / custom.bib # 最终报告 LaTeX 源码与参考文献
│   ├── fig_method_overview.tex # 主架构方法图（双草稿无损并行验证流水线）
│   └── fig_kv_architecture.tex # KV-Cache O(1) 游标回滚与 CUDA Graph 架构图
└── proposal/                 # Phase 1 ACL 开题报告
```

---

## 快速复现与运行指南

### 1. 运行单元测试（CPU / MPS / CUDA 均可秒级运行）
```bash
PYTHONPATH=src pytest tests -v
# 或使用标准库 unittest：
python3 -m unittest discover -s tests -v
```

### 2. 命令行单条对比体验
```bash
# GPU 编译加速模式（小模型草稿）
PYTHONPATH=src python -m specdec.cli \
    --target /cpfs01/cuidi/ckpts/specdec/Qwen3-8B \
    --draft /cpfs01/cuidi/ckpts/specdec/Qwen3-0.6B \
    --drafter small_lm --k 4 --compile

# 零额外显存 N-gram Prompt Lookup 模式
PYTHONPATH=src python -m specdec.cli \
    --target /cpfs01/cuidi/ckpts/specdec/Qwen2.5-7B-Instruct \
    --drafter lookup --k 5 --compile
```

### 3. 启动交互式流式 Web Demo
在阿里云服务器启动服务：
```bash
PYTHONPATH=src /cpfs01/cuidi/envs/specdec_env/bin/python demo/app.py \
    --target /cpfs01/cuidi/ckpts/specdec/Qwen2.5-7B-Instruct \
    --draft /cpfs01/cuidi/ckpts/specdec/Qwen2.5-0.5B-Instruct \
    --device cuda:7 --port 7860
```
在本地电脑建立 SSH 端口转发后打开浏览器访问 `http://127.0.0.1:7860`：
```bash
ssh -N -L 7860:127.0.0.1:7860 aliyun
```
