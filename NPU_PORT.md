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

## 7. NPU Graph：目前被 CANN 挡住

`src/specdec/npu_runner.py` 提供了与 `StaticModelStepper` 接口完全一致的 `NpuGraphStepper`
（`cache_len` / `reset` / `rollback_to` / `forward` / `register_compiled_shape` / `_compiled_fns`），
`SpeculativeDecoder` / `VanillaDecoder` / `SmallModelDrafter` 一行不改即可接入。但捕获失败：

- 单算子可捕获（2000×`add_`：13.6×，0.92 µs/op vs 12.5 µs）；
- HF model forward 捕获一律失败：
  - `AclmdlRICaptureEnd … 107025「capture model contains a stream that was not joined」`
    （`capture_error_mode="relaxed"`、显式 `stream=current_stream()` 均无效）
  - 去掉 StaticCache（`use_cache=False`）后仍失败：`AclrtSynchronizeStreamWithTimeout(copy_stream) 107027`
    → forward 内部存在走 `copy_stream` 的 H2D 拷贝，Ascend 图捕获不允许未 join 的跨流拷贝。

下一步可试：换 torch_npu/CANN 版本组合；或绕开 HF forward 手写 decode 图；
或用现成图引擎（chitu / vLLM-ascend）量"a 的 headroom"做对照。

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
| `results/npu_qwen25_7b_full30_tq2.json` | 30 条 prompt 正式结果（TQ=2 + sdpa） |
| `results/npu_qwen25_7b_tq2.json` | 12 条 prompt 子集 + n-gram 上界消融 |
| `results/npu_probe_eager.json` | 未调优基线（默认环境，6 条 prompt） |
