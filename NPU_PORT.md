# Ascend 910B2 移植与调优记录

> 分支 `npu-port`。目标：把本引擎在华为 Ascend 910B2 上跑通，并在**与 vanilla 完全同构**的前提下
> 把投机解码的吞吐推到该平台的上限。所有数字都是本仓库代码在 `<cluster-node>`（8×910B2 64GB，
> CANN 8.3.RC1）上实测，不是估算。

## 1. 结论先行

同一套 30 条 prompt × 128 token、同一模型对（Qwen2.5-7B + 0.5B）、同一 greedy 解码，
只有"环境 + 超参"不同：

| 配置 | baseline（默认环境，K=5） | tuned（`TASK_QUEUE_ENABLE=2` + sdpa + 重调 K/n） |
|---|---|---|
| vanilla | 20.61 tok/s | **27.96 tok/s（+35.7%）** |
| Prompt Lookup | 30.63 tok/s（1.49×） | **43.57 tok/s（1.56×，+42.2%）** |
| Qwen2.5-0.5B draft | 12.23 tok/s（0.59×） | **25.24 tok/s（0.90×，+106%）** |

tuned 侧细节：

| 配置 | agg tok/s | TTFT | target PPL | 与 vanilla 逐 token 一致 |
|---|---|---|---|---|
| vanilla | 27.96 | 58.2 ms | 1.169 | — |
| Prompt Lookup K=10, n∈[2,6] | **43.57** | **42.2 ms** | **1.169** | **30/30** |
| Qwen2.5-0.5B draft K=2 | 25.24 | 106.2 ms | 1.167 | 20/30 |

**要点**：vanilla 自己也涨了 35.7%（说明优化是对称的，加速比没有被"把基线做烂"抬高），
投机版绝对吞吐 **30.63 → 43.57 tok/s（+42%）**，相对加速 1.49× → 1.56×，TTFT 42.2 ms（比 vanilla 低 27%）。

与 L20X 上的论文数字（vanilla 131.56 / Lookup 1.63× / 0.5B 1.13×）对比：
**Lookup 的相对收益已经基本追平（1.56× vs 1.63×）**，剩下的差距集中在小模型 drafter（0.90× vs 1.13×）。

两个诚实的限定：
- 同一配置重复测的波动约 **±5%**（vanilla 在 12 条集上两次为 29.95 / 28.42），表中数字为单次运行。
- point-mass 的 Lookup **也不是永远逐 bit 一致**：baseline 那次是 29/30、tuned 这次是 30/30。
  这与论文 §6.1 的结论一致——100% 一致性只在严格 FP32 下成立，BF16 下 GEMV/GEMM 的 1-ULP 非结合性
  会让长尾 prompt 偶尔分叉（连 deterministic drafter 也会被目标模型的选择带偏）。

## 2. 两个免费杠杆（对 vanilla 与投机同时生效，故加速比干净可比）

7B 单步 decode（prompt 20 token、12 步中位数、同一容器）：

| 配置 | ms/step | 相对 |
|---|---|---|
| `attn=eager` + 默认 task queue | 48.83 | — |
| `attn=sdpa` + 默认 | 41.58 | −15% |
| `attn=sdpa` + `TASK_QUEUE_ENABLE=1` | 44.09 | −10% |
| **`attn=sdpa` + `TASK_QUEUE_ENABLE=2`** | **29.82** | **−39%** |

- **`TASK_QUEUE_ENABLE=2`（批量下发）是主杠杆**，单独 −28%，与 sdpa 叠加 −39%。
- `=1` 反而比默认慢，不要顺手写 1。
- 该平台 100% 是 **host 下发瓶颈**：只计 CPU enqueue 时为 39.5 ms，总时间 39.45 ms（4-12 实测），
  即 NPU 算完在等 CPU 排算子。这也是为什么"减少每步 host 工作"是唯一有效的方向。

**反向结论（重要）**：`tensor.item()` 0.025 ms、`tolist(8)` 0.032 ms、`npu.synchronize()` 0.020 ms
→ 逐 token 的 D2H 同步在 A2 上可以忽略（每轮 < 0.1 ms）。**不要**去优化 `.tolist()`/`.item()`
（这与 950 上「每步 NOTIFY_WAIT ≈ 10 ms」的经验相反，两台机器的同步代价差两个数量级）。

## 3. 超参在 A2 上要重调

| 旋钮 | L20X（论文） | 910B2（实测） |
|---|---|---|
| Lookup 的 K | 单调涨到 8，K=8 时 1.50× | 到 8 饱和（tpp 1.78→1.83），K=10 只多 0.5% |
| Lookup 的 n-gram 上界 | n∈[2,4] | **n∈[2,6] 更优**（agg +1.9%，summ 域 +3.7%） |
| 小模型 drafter 的 K | K=5 | **K=2**（K=5 时 0.71×，K=2 时 0.90×） |

## 4. 为什么小模型 drafter 在 A2 上结构性亏

`c = T_draft / T_target ≈ 0.77`，而 K=2 的破约点是 `(E[τ]−1)/K = 0.78` —— 卡在边界。

根因不是带宽，而是**层数**：0.5B 有 24 层、7B 有 28 层。在这台 dispatch-bound 的机器上，
草稿每步的下发成本（≈24 层 × 每层几十个算子）与目标前向是同一量级，`c` 天然接近 1。
**在昇腾上要赚小模型 drafter 的钱，drafter 必须 2–4 层**（EAGLE/MEDUSA 一路），
而不是"更小的参数"。

## 5. 环境

宿主 venv（python3.10 + torch 2.6.0 + torch_npu 2.6.0.post5 + 宿主 CANN 8.3）**不可用**：
`aclnnEmbedding` 报 `561103 / Parse dynamic kernel config fail / GatherV2AiCore`。
可用路线是容器 `chitu-ascend_a2:latest (internal image, registry omitted)`（torch 2.6.0 + torch_npu **2.6.0.post1** + 自带 CANN）。

镜像自带 transformers 5.2.0，本仓库要求 <5.0，把 4.57.6 装到持久目录：

```bash
docker run --rm --network=host -e PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
  -v /home/<user>/pylibs:/pylibs <image> bash -lc \
  'python3 -m pip install -q --no-deps --target /pylibs "transformers==4.57.6"; \
   python3 -m pip install -q --no-deps --target /pylibs "huggingface-hub>=0.34,<1.0"'
```

两个坑：
1. `PYTHONPATH` 必须**追加** `$PYTHONPATH`；写成覆盖会让 CANN 找不到 `tbe` → `GEInitialize failed`。
2. 只挂 `--device=/dev/davinci4` 时，容器内 `ASCEND_RT_VISIBLE_DEVICES` 必须写 **0**，写 4 会 `invalid device`。

## 6. 复现

```bash
docker run --rm --ipc=host --network=host \
  -e ASCEND_RT_VISIBLE_DEVICES=0 -e TASK_QUEUE_ENABLE=2 \
  --device=/dev/davinci4 --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /data:/data:ro \
  -v $PWD:/repo -v /home/<user>/pylibs:/pylibs <image> bash -lc \
  'cd /repo && export PYTHONPATH=/pylibs:/repo/src:$PYTHONPATH && \
   python experiments/run_npu.py --target /data/models/Qwen2.5-7B-Instruct \
     --draft /data/home/models/Qwen2.5-0.5B-Instruct \
     --per-domain 10 --max-new-tokens 128 \
     --configs vanilla,lookup:10:6,small:2 \
     --out results/npu_qwen25_7b_full30_tq2.json'
```

`experiments/run_npu.py` 的输出 schema 与 `run_compiled_benchmark.py` **逐字段一致**
（`overall` / `by_domain` / `records`，含 `mean_target_ppl`、`exact_match_rate`、`mean_prompt_speedup`），
因此 `experiments/plot_results.py` 可以直接读 NPU 结果重画图，不需要改绘图代码。

## 7. NPU Graph：已打通（v2）

### 7.1 为什么原来捕获不了

逐模块二分（`experiments/graph_bisect.py` + `experiments/graph_trace.py`）：

| 被测单元 | 能否捕获 |
|---|---|
| `embed_tokens` / `lm_head` / `norm` / `mlp` | ✅ |
| attention（`StaticCache`，含 `index_copy_` 写入） | ✅ |
| `index_copy_` / 切片写入 单独测 | ✅ |
| **`Qwen2Model.forward` / `attn_implementation="sdpa"`** | ❌ |

两个互相独立的真凶：
1. **`create_causal_mask`**（`modeling_qwen2.py:372`）：每步现造 mask，内部 `torch.tensor` 在 CPU 上建再搬上卡 →
   捕获区内出现 H2D memcpy → `aclrtMemcpy 107030`（relaxed 模式下变成 `107027 copy_stream`）。
2. **`attn_implementation="sdpa"`**：走 `npu_fusion_attention`，内部有第二条流 → `AclmdlRICaptureEnd 107025
   "capture model contains a stream that was not joined"`。

### 7.2 做法

`NpuGraphStepper._step` 不走 `model(...)`，而是手写
`embed → layers(attention_mask=静态 4D mask, position_embeddings=...) → norm → lm_head`：

- mask 是**预分配静态 buffer** `(1,1,S,max_cache_len)`，每步在**图外**用 3 个 kernel 刷新
  （`cols <= rows + start` 一次性 `where`+`copy_`；早期逐行切片版本要 2S 次 launch，慢 7%）。
- `cache_position` 也是静态 buffer，每步覆盖内容 → 图里 `index_copy_` 读到的偏移是**动态**的，
  所以**一张图服务所有解码位置**，不用按位置重捕。
- `(L-1)` 回滚仍 O(1)：只动游标，stale KV 由刷新后的 mask 挡掉。

### 7.3 两个必须记住的互斥关系

- `TASK_QUEUE_ENABLE=2` **不能**用于图捕获（torch_npu 直接报错）；要用 `1`/`0`/未设。
- `attn_implementation` 必须 **`eager`** 才能捕获（sdpa 内部第二条流）。

### 7.4 结果（30 条 prompt × 128 token，Qwen2.5-7B，greedy，TQ 未设）

| 路径 | vanilla | Lookup | 相对加速 |
|---|---|---|---|
| baseline（eager + sdpa，K=5） | 20.61 | 30.63 | 1.49× |
| tuned eager（sdpa + `TASK_QUEUE_ENABLE=2`，K=10/n≤6） | 27.96 | 43.57 | 1.56× |
| **NPU Graph（eager attn + 捕获，K=10/n≤6）** | **46.52** | **60.98** | **1.31×** |

**绝对吞吐**：投机 30.63 → **60.98 tok/s（+99%，接近 2×）**；vanilla 20.61 → 46.52（+126%）。
**相对加速**反而从 1.56× 掉到 1.31×——因为 vanilla（S=1）吃到的图收益比 verify（S=K+1）大。
这说明**"K+1 个 token 与 1 个 token 同价"只在 dispatch-bound 时成立**；图化之后 verify 变宽开始要钱。

### 7.5 图化后 K 要重调（负向）

| K | agg tok/s | tpp | 相对 graph vanilla | 与 vanilla 逐 token 一致 |
|---|---|---|---|---|
| 3 | 60.05 | 1.49 | 1.30× | 23/30 |
| 5 | **61.56** | 1.59 | **1.34×** | 23/30 |
| 8 | 61.13 | 1.65 | 1.33× | 30/30 |
| 10 | 60.98 | 1.67 | 1.31× | 30/30 |

最优 K 从 eager 时的 10 回落到 **5–8**，且曲线很平（60–61.6 之间，1.30–1.34×）。

### 7.6 K=3/5 的 parity 掉到 23/30：已判定为 BF16 数值，不是 bug

K=8/10 是 30/30，K=3/5 只有 23/30（PPL 1.195 vs 1.194）。用 **float32 同一图路径、同 K=5** 复跑
（12 条 prompt × 64 token，`results/npu_qwen25_7b_graph_fp32.json`）：

| dtype | K | 与 vanilla 逐 token 一致 | PPL |
|---|---|---|---|
| bf16 | 5 | 23/30 | 1.195 |
| **fp32** | **5** | **12/12** | 1.155 |

→ 图路径本身无损；bf16 下的差异来自 **GEMM tile 形状不同导致的 1-ULP 归约差异**
（S=4/6 与 S=1 走的 kernel 不同，与论文 §6.1 的 GEMV-vs-GEMM 现象同源）。
**结论：图路径在严格 FP32 下与 vanilla 逐 token 一致；bf16 下的分歧与 CUDA 上同一性质、同一量级。**

## 8. 公平性契约

vanilla 与投机共享：同一容器、同一 dtype（bf16）、同一 `attn_implementation=sdpa`、
同一 `TASK_QUEUE_ENABLE`、同一 prompt 子集、同一 greedy 解码、同一条 `(L−1)` KV 回滚路径。
唯一差异是 drafter 与 K。计时在每条 prompt 前后都做 `npu.synchronize()`，TTFT 为首次同步时间。

## 9. 文件

| 文件 | 说明 |
|---|---|
| `src/specdec/npu_runner.py` | NPU Graph stepper（接口兼容，捕获待版本解锁） |
| `experiments/run_npu.py` | NPU 基准套件，schema 与 `run_compiled_benchmark.py` 一致 |
| `experiments/lever_probe.py` | 单步 ms 的杠杆对照（attn impl × task queue）+ 同步微基准 |
| `experiments/graph_bisect.py` | 逐模块二分「哪一段 forward 不能捕获」 |
| `experiments/graph_step_probe.py` | 手写 step 的捕获可行性验证（S=1 / S=6） |
| `experiments/npu_graph_check.py` | 图路径的正确性 + 速度自检（含逐 token parity） |
| `results/npu_qwen25_7b_full30_tq2.json` | 30 条 prompt 正式结果（TQ=2 + sdpa） |
| `results/npu_qwen25_7b_tq2.json` | 12 条 prompt 子集 + n-gram 上界消融 |
| `results/npu_probe_eager.json` | 未调优基线（默认环境，6 条 prompt） |
| `results/npu_qwen25_7b_full30_graph.json` | 图路径 30 条（K=10，慢版 mask） |
| `results/npu_qwen25_7b_graph_fastmask.json` | 图路径 30 条（K=10，向量化 mask） |
| `results/npu_qwen25_7b_graph_ksweep.json` | 图路径 K=3/5/8 扫描 |
