---
tags:
  - 论文分析
  - llm-serving
  - 性能建模
  - 芯片建模
  - 解析模型
  - 全栈仿真
  - 清华
  - ieee-cal
arxiv: "无（IEEE CAL 2026，DOI 10.1109/LCA.2026.3752142）"
authors: Xinhao Yang*, Yu Zhu*, Tianyu Liao*, Tongxin Xie, Zhenhua Zhu†, Yu Wang（* 同等贡献，† 通讯）
institutions: 清华大学 NICS-EFC 实验室
source: https://github.com/thu-nics/uni3sim
created: 2026-11-30
rating: ⭐⭐⭐⭐⭐（建模严谨性 ⭐⭐⭐⭐⭐ / 工程可复现性 ⭐⭐⭐⭐ / 结论外部效度 ⭐⭐⭐⭐）
venue: IEEE Computer Architecture Letters (CAL) 2026, 4 页
open_source: true（Apache-2.0，thu-nics/uni3sim，157★/20 fork，含 689 个机制微基准参考与 Git-LFS 数据集）
---

# Uni³Sim / ArchPrism：芯片到系统的 LLM 服务仿真（When Kernel Meets System: Chip-to-System Modeling across AI Hardware for LLM Serving）

## 一、论文概览

| 属性 | 内容 |
|------|------|
| **论文标题** | When Kernel Meets System: Chip-to-System Modeling across AI Hardware for LLM Serving |
| **论文中系统名** | **ArchPrism**（论文正文用它；仓库/网站用 **Uni³Sim**） |
| **机构** | 清华大学 **NICS-EFC 实验室**（汪玉组 / 朱振华组） |
| **作者** | Xinhao Yang\*, **Yu Zhu**\*, Tianyu Liao\*, Tongxin Xie, Zhenhua Zhu†, Yu Wang（仓库 README）；论文完整列表另含 Yukun Xue、Zhaoshi Li、Xiuhong Li、Baodong Wu、Wen Li、Qiuli Mao、Boxun Li、Xiaoming Chen、Guohao Dai、Zhangming Zhu、Huazhong Yang、Yuan Xie |
| **发表** | **IEEE Computer Architecture Letters (CAL) 2026**，**4 页**（Letter 体裁，篇幅极短） |
| **DOI** | [10.1109/LCA.2026.3752142](https://doi.org/10.1109/LCA.2026.3752142) |
| **arXiv** | ❌ 无。OpenAlex 有摘要，IEEE 全文需订阅 |
| **代码** | ✅ [thu-nics/uni3sim](https://github.com/thu-nics/uni3sim)，Apache-2.0，157★/20 fork |
| **项目页** | [thu-nics.github.io/uni3sim-website](https://thu-nics.github.io/uni3sim-website/) |
| **联系** | Zhenhua Zhu `zhuzhenhua@mail.tsinghua.edu.cn` |

### 一句话总结

Uni³Sim 不是一个仿真器，而是**一个把三套独立建模拼成一条「算子 → 芯片 → 系统」链路的装配体**：计算侧用"需求/容量"两步解析式（ArchPrism，本文的 CAL 论文），通信侧直接以 git submodule 引入 [[Knowledge/论文分析/推理系统/ProtoBridge LLM-to-Packet 超节点互连仿真 深度技术分析|ProtoBridge]] 的白盒代理，内存侧论文标注"待发表"；系统侧不重写 vLLM/SGLang 的调度器，而是**真的实例化它们的 Scheduler 类**，把虚拟执行时间喂回去——因此它同时消掉了"硬件→算子"和"算子→系统"两个 gap。

### 我的一句话定位（非论文自述）

> **Uni³Sim = rLLM/LLM-Emu 的「框架在环」思想 + GenZ 的「解析 roofline」思想 + ProtoBridge 的包级通信模型，用一套极端的「证据分级 / 反拟合」纪律强行缝合在一起。**
>
> 它真正的贡献不是精度（7\~13% 在同类里是中游，远不如 LLMServingSim 2.0 的 0.95%），而是**把「哪些参数是测量出来的、哪些是推导的、哪些还是占位符」写成了可执行契约**——文档里明确禁止"用评测误差去选公式"，代码里 `src/` 全域 0 处 MAPE。这一点在同代 artifact 里极其罕见。

### ⚠️ 先纠正一个预期：**没有"Uni³Sim 论文"**

README 的引用区把三根支柱分别指向三篇论文：

| 支柱 | 对应论文 | 状态 |
|---|---|---|
| **计算建模** | *When Kernel Meets System*（IEEE CAL 2026） | ✅ 已发表（本文主体） |
| **通信建模** | *Making Protocol Effects Explicit*（HPCA 2027, arXiv 2611.30191） | ✅ 已发表（= ProtoBridge） |
| **内存系统建模** | — | ❌ README 原话：**"Citation pending public release"** |

所以「分析 Uni³Sim 的论文」= 分析 **CAL 那篇 4 页 Letter** + 两个已发表支柱 + **一个大面积没有论文支撑的内存模型**。第三根支柱缺失，是理解这个项目可信度边界的第一把钥匙。

---

## 二、研究背景：两个 gap

论文的动机结构非常清晰，而且**用两个数字把两个 gap 各自量化了**：

### 2.1 Gap 1：hardware → kernel

同一 workload 在不同硬件上行为不同。现有 kernel 预测器要么按 kernel 名查表（换个硬件就废），要么用峰值算力/峰值带宽的 roofline（忽略实际可达率与请求级并发）。→ 需要显式建模"有效容量"。

### 2.2 Gap 2：kernel → system

**kernel 延迟本身不能预测 serving 指标。** 论文给的锚点数字：

> Qwen3-4B on **Ascend 910B at 4 req/s**：**只用 kernel 预测会把 TTFT 低估 58.8%**。

原因是 kernel 时序与调度/批处理动态耦合：一批 kernel 的完成时间决定下一次调度决策，而调度决策又改下一批的形状。任何"离线算子表 → 事后相加"的路径都会丢掉这个反馈环。

### 2.3 三个 gap 的统一表述

| 层 | 传统做法 | 失效原因 |
|---|---|---|
| 算子级 | 查表 / 逐 kernel 拟合 | 换硬件即失效；无法外推 |
| 系统级 | 固定算子表 + 事后聚合 | 丢失"完成时间 → 调度 → 新形状"的闭环 |
| 跨层 | 两套模型各调各的 | 中间量（wave 数、cache miss、memory traffic）无人对齐 |

---

## 三、技术方法

### 3.1 总架构：两层 + 一条反馈环

```mermaid
flowchart TB
    subgraph S["Serving 层（系统）"]
      W["Workload / 请求<br/>ShareGPT、长度、prefix、到达"] --> SCH["真实框架调度器<br/>vLLM v1 Scheduler / SGLang"]
      SCH --> DAG["逻辑算子 / 通信 / 迁移 DAG"]
    end
    subgraph K["Kernel 层（芯片）"]
      DAG --> DEM["① 需求：语义/布局/launch →<br/>wave、cache miss、memory traffic、typed work"]
      DEM --> CAP["② 容量：HWSpec 资源树<br/>t = max_groups Σ(demand/capacity) + C_launch"]
      CAP --> PRED["单次调用延迟 / 瓶颈 / 缺口声明"]
    end
    PRED --> TL["全局虚拟时间线<br/>Host 侧 + Device 侧双轨"]
    TL --> FB["完成 / token / KV / 队列状态"]
    FB -.反馈.-> SCH
```

关键点：**反馈环是显式的**（`FB -.-> SCH`）。论文 §"Serving layer" 明确写："predicted service changes subsequent batching, so a fixed offline batch table is a different experiment."

### 3.2 Kernel 层：两步法（ArchPrism 的核心）

**第一步 — 把 workload 需求算成"架构中间量"**，与时间无关：

- **计算需求**：按 **Matrix / Tensor/Cube、Vector、Reduction、SFU、ALU** 分别计 typed work（含 compiler lowering、tile padding/tail、worker 分配、不可分割的串行请求）。文档明确：Softmax 可能要同时占 Vector、Exp、Div 和 reduction 资源，**不许用一个笼统的 efficiency 糊过去**。
- **内存需求**：区分「逻辑张量字节 / 源发起的 load-store traffic / 经合并-cache-replay-事务粒度之后的物理字节与事务数」。GPU 路径 `Producer → L1 → L2 → DRAM`，NPU 路径 `DMA/MTE → SRAM/UB → GM`，不存在的节点要删掉、未知的要暴露。
- **同步与中间状态**：barrier、semaphore、reducer、split scratch、workspace、生产者-消费者缓冲，只在源码或 ABI 能确立依赖与生命周期时才计入。

**第二步 — 用统一公式求有效容量与服务时间**：

$$t=\max_{g}\left(\sum_{i\in g}\frac{\text{demand}_i}{\text{capacity}_i}\right)+C_{\text{launch}}$$

即：**硬件每个组件是一个带吞吐容量的 Resource；共享同一硬件的 Resource 分组，组内需求相加，组间取 max。** 这是 `src/kernel/hardware_spec.py` 的开头两行注释，也是全模型的骨架（roofline 的通用化：不是只有算力/带宽两组，而是任意多组共享资源）。

计算时间按资源分别求解，而不是把 FLOPS 加总：

$$P_k^{\rm eff}=N_{\rm active}P_k^{\rm unit}\eta_{k,\rm shape}\eta_{k,\rm schedule},\qquad T_k=\frac{OP_k}{P_k^{\rm eff}}$$

有 worker 映射时取最慢 worker 的串行服务之和：

$$T_{\rm typed}=\max_w\sum_s\left(\frac{OP_{s,w}}{P_s^{\rm unit}}+N_{s,w}\tau_s\right)$$

### 3.3 四个算子实例化的自洽性检查

文档为 GEMM / FlashAttention / Fused-MoE / Vector 各给了实例化路径，并且都要求先通过"守恒检查"（操作数、字节数、事务数守恒）再谈时间。

### 3.4 Serving 层：真正的「框架在环」

这是我认为**最被低估的工程贡献**。`src/serving/backend/vllm.py` 的第一段 docstring：

> *"No-GPU adapter for the **real vLLM v1 Scheduler** control plane. The native construction path **instantiates `vllm.v1.core.sched.Scheduler` directly**. It supplies the KV capacity instead of starting a worker profiler, and feeds fabricated `ModelRunnerOutput` objects back after the virtual execution time has elapsed. **No model runner, weights, CUDA context, KV tensor, or sampler is created.** All vLLM imports are lazy..."*

同目录还有 `sglang.py`（真 SGLang `Req` / `ScheduleBatch` / `EAGLE` 类）与 `sglang_native.py`。README 也明说借鉴 rLLM（ASPLOS'27）。

**为什么这很关键**：Vidur / LLMServingSim 这一系是自己重实现调度逻辑，于是"调度保真度"永远是可疑项；Uni³Sim 直接把**版本钉死的真实调度器**跑在虚拟时间上，并用 `--vllm-sdk-python` / `--vllm-source-root` / `--vllm-cache-layout` 三个参数强制提供 SDK 与源码快照。代价是环境极重（vLLM 0.11.0 与 0.30.0 两个契约分支并存），收益是**调度语义不需要自证**。

### 3.5 通信层的接入方式：四重内容寻址

`src/kernel/predictors/protobridge/` 下有三个文件：`upstream.py`（加载器）、`adapter.py`（1047 行契约适配）、`PROVENANCE.md`（158 行溯源声明）。

`upstream.py` 的做法是**按内容寻址导入**，而不是普通 import：

```python
_RE_COMMIT   = r"^- Upstream commit: `([0-9a-f]{40})`$"
_RE_SOURCE   = r"^- Source SHA256: `([0-9a-f]{64})`$"
_RE_LICENSE  = r"^- License: GPL-2.0-only.*SHA256 `([0-9a-f]{64})`"
```

`PROVENANCE.md` 同时钉住 **commit + 源文件 SHA256 + license SHA256 + 路径**，任一项不匹配就 **fail closed**（"a stale or missing checkout fails loud instead of silently importing an unverified upstream revision"）。

### 3.6 证据分级：一份可执行的反拟合宪法

`docs/kernel_performance_model.md` §10 定义了五级证据成熟度，并写了一句我认为是全文最有分量的话：

> **"Target production operator/kernel/Serving durations cannot train, regress, interpolate, select thresholds, or correct residuals. Holdout/cross-validation or calling the process calibration does not alter that rule. Reproducing a complete production operator and storing its duration as a mechanism parameter is still fitting."**

以及 §11 的四个契约等级（`complete` / `partial` / `aggregate_only` / `compatibility`），并要求缺失语义必须在边界 **raise**，不许静默回退（"No silent old-formula/default-hardware fallback is allowed"）。

---

## 四、实验评估（论文口径）

| 项目 | 结果 |
|---|---|
| Kernel MAPE | **7.0% \~ 13.0%**，**883 个 case**，覆盖 A800 / C500 / Ascend 910B |
| Serving TTFT | 15 个配置 × 3 个 QPS：**0.6% \~ 21.2%** |
| Serving TPOT | 同设置：**1.0% \~ 9.4%** |
| DeepSeek-R1 on 8×H200 | throughput-interactivity（**P90**）曲线误差 **2.8% \~ 10.9%** |
| 动机锚点 | Qwen3-4B / Ascend 910B / 4 req/s：kernel-only 低估 TTFT **58.8%** |

> 🔍 **注意报告口径的成熟度**：CAL 这篇明确区分了 MAPE 与 P90，明确给了区间下限与上限而不是单个均值，也明确写了"883 cases"的覆盖面。这比同代很多论文（包括 [[Knowledge/论文分析/推理系统/ProtoBridge LLM-to-Packet 超节点互连仿真 深度技术分析|ProtoBridge]] 摘要里那个口径错配的 "55.7% → 11.8%"）规范得多。**21.2% 的 TTFT 上界是坏点，作者没有藏。**

---

## 五、我做的增量审计（本节是核心）

> 本节所有数字来自 2026-11-30 的完整克隆、全仓 grep 与 GitHub API，不是从文档转述。

### 5.1 仓库画像：5 个 commit、0 个测试、72 万行 Python

| 指标 | 值 |
|---|---|
| 创建 / 最后 push | 2026-11-11 / 2026-11-24（**13 天**） |
| **commit 数** | **5**（2 个 `yangxinhao@infini-ai.com`、2 个 `Popuffu@qq.com`、1 个 noreply） |
| Star / Fork | **157 / 20**（两周内） |
| 许可证 | Apache-2.0 |
| **Python 总行数** | **722,489 行 / 1,527 个文件**（不含 `third_party/`） |
| 其中 `src/kernel` | 187,345 行 |
| 其中 `src/serving` | 101,177 行 |
| 其中 `evaluation/` | 141,167 行 / 208 个脚本 |
| 文档 | 1,157 行（`docs/` 两篇，质量极高） |
| 依赖 | **仅 3 个**：`numpy`、`PyYAML`、`zstandard==0.25.0` |
| **测试文件** | **0**（全仓 `*test*` / `conftest` / `pytest.ini` 命中数 = 0） |

> 🔍 **两个矛盾的观察放在一起才成立**：
>
> 1. **5 个 commit 冲出 72 万行** —— 这个仓库不可能是逐次人工提交长出来的，几乎必然是私有开发 + 一次性落地（对比 ProtoBridge：307 个 commit，其中 **300 个作者是 `Claude Code`**）。文档里到处是 `codex round N, finding K` 式的对拍记录，说明研发重度依赖 AI。
> 2. **0 个测试，但有 208 个评测脚本** —— 这是一个清醒的取舍：**研究 artifact 的价值在"对测量的验证"，不在"对代码的回归测试"**。但代价同样真实：**这 72 万行解析公式没有任何回归保护**，任何一次重构都只能靠重新跑评测来发现问题。
>
> 我的判断：这是"验证优先于测试"的合理取向，但**对一个声称要被社区复用的工具来说，0 单测是可维护性上的实质风险**，尤其当 `src/kernel/predictors/vector.py` 单文件 22,587 行、`hardware_spec.py` 18,170 行时。

### 5.2 参数即证据：689 份机制微基准参考

模型宣称"不拟合目标算子延迟"，那参数从哪来？答案在 `microbench/*/references/*.json`：

| 硬件 | 参考 JSON 数 |
|---|---:|
| `ascend_910b` | 246 |
| `nvidia_h200` | 145 |
| `metax_c500` | 144 |
| `nvidia_a800` | 108 |
| 无 `hardware_id` 字段 | 46 |
| **合计** | **689** |

每一份的 schema（以 `add_rmsnorm_key31_residual_reload_completion_chain_cann_8_5_1.json` 为例）：

```json
{ "schema_version": 1,
  "hardware_id": "ascend_910b",
  "software_revision": "CANN 8.5.1",
  "capture_baseline": "da9f032c91ad0d484e53aa5ba2e9375fea4a51bf",
  "service": "add_rmsnorm_key31_residual_reload_completion_chain",
  "scope": "exact BF16 T1024/H16384 key31, all-47-AIV maximum-worker 44-request completion",
  "request_size_unit": "source_split_d_residual_reload_chains",
  "service_time_unit": "ns_per_44_request_max_worker_chain" }
```

**四件事被同时钉住**：硬件 ID、**软件版本**（CANN 8.5.1）、**采集基线 commit**、以及**服务的物理范围与单位**。这在同类 work 里是罕见的工程纪律——绝大多数"解析模型"论文的参数表只有一列数字。

代码侧的对应物：**83 个 SHA256 常量**、**72 个 `load_*` 机制加载函数**（分布在 15 个文件），并把 128 个符号再导出进 `hardware_spec.py`。

### 5.3 「反拟合」是真执行还是文档口号？——我查了

这是本文最该被验证的一条，因为 [[Knowledge/论文分析/推理系统/ProtoBridge LLM-to-Packet 超节点互连仿真 深度技术分析|ProtoBridge]] 的 AE 分仓恰好在这点上翻过车（文档写 "zero fitted constants"，代码里 `tree_credit_C=0.24` 是硬编码）。

**查法一：模型代码里有没有误差反馈？**

```bash
grep -rn "MAPE\|mean_absolute" src/
→ 0 个文件命中
```

**结论：执行了。** 误差指标只存在于 `evaluation/`，`src/` 里没有任何以误差为目标的反向通道。

**查法二：参数命名里有没有"逐形状"的曲线拟合？**

72 个 `load_*` 函数里，**8 个（11%）**带明确的形状数字：

```
load_aic_grouped_matmul_k2880_output_tile_service
load_aic_grouped_matmul_k2880_wide_base_tail_service
load_aic_grouped_matmul_m32_short_source_prelude_service
load_aic_grouped_matmul_step4_w2_bounded_b_ring_extension_service
```

其余 64 个是机制级命名（`mte2_nd2nz_large_contiguous`、`deterministic_split_k_source_queue`、`cold_operand_pair_stream`）。

> 🔍 **这是我能给出的最细的判断**：`k2880` / `m32` / `step4_w2` 这类命名说明**分解已经下探到具体 K/M 值**，与文档 §10 自己划的红线（"Reproducing a complete production operator and storing its duration as a mechanism parameter is still fitting"）只隔一层。它们形式上仍是"部分机制"而非"完整算子"，所以不违规——**但"白盒"这个词在这里的含义是"每个数都有物理出处"，不是"每个数都能从第一性原理推出"**。11% 的比例说明这个下探是例外而非常态，可接受；不过读者引用"no fitting"时应该知道它指的是前者。
>
> 另外文档还自己留了一个口子：`typed_service_unavailable` 被点名用于 **"H200 ordinary 0.11 greedy argmax"**——即 H200 上一个具体场景被显式声明为"仅验证 launch，计价被拒"。**主动写出自己不支持什么**，这是我最认可的一处。

### 5.4 最锐利的一条：仓库自己把三个平台的通信模型标成"不可用于论文结论"

`src/kernel/predictors/protobridge/PROVENANCE.md` 原文：

> *"The adapter also registers explicitly **non-production profiles** for `nvidia_a800`, `metax_c500`, and `ascend_910b` ... every result that consumes them is marked **`projected_with_protobridge_development_only`**, which is **unsupported for accuracy, publication, hardware-comparison, or DSE claims.**"*

并逐项列出仍是占位符的参数：

> *"Placeholder inputs requiring later source-backed update: `eta_ring=0.40`, tree/NVLS efficiencies, credit BDP values, 8 MiB bulk chunk, switch floor, FEC fields, retry-source fields, and `credits=64`."*

而 CAL 论文的评测平台**恰好就是 A800 / C500 / Ascend 910B**。

> ⚠️ **必须说清这个矛盾的性质，否则会误读成"作者造假"**：
>
> 1. ProtoBridge 上游**只给了 H200 的 profile**，A800/C500/910B 的通信参数是 Uni³Sim 自己按用户确认的链路规格（A800 8×25 GB/s NVLink、C500 3×64 GB/s MetaXLink、910B 7×28 GB/s HCCS，startup 55/100、5/10、60/60 µs）**推导**出来的，属于"developer 自建 profile"。
> 2. 这个标记会**真的显示在 HTML 报告里**：`evaluation/reporting/serving_swimlanes.py` 会渲染警告 "Development communication inputs; performance conclusions unvalidated"。
> 3. 因此正确的表述是：**论文的 kernel MAPE（7\~13%）是可信的**（计算侧走的是 ArchPrism 自己的机制路径）；但**多卡 serving 结果（TP2/EP2）中通信占主导的那部分，作者的内部标记是"未经校验"**。TP1 单卡配置不受影响。
>
> **这是本文最需要作者补充说明的地方**：论文正文没有提这个 development-only 状态。一个 4 页 Letter 放不下可以理解，但 artifact 里既然已经有这个标记，正文至少应该有一句限定。

### 5.5 H200 支持的代价：18 个诊断脚本

`evaluation/kernel/` 下有 **18 个 H200 专属脚本**，其中 **15 个是 diagnostics / counterfactual**：

```
h200_fa3_gqa_gap_scaling_diagnostic.py
h200_gemm_l2_counterfactual.py
h200_moe_bm128_wave_traffic_diagnostic.py
h200_moe_w1_traffic_counterfactual.py
h200_w2_grouped_timing_diagnostic.py
h200_w2_topcase_pipeline_counterfactual.py
...
```

而 A800 / C500 / Ascend 没有任何对应文件。

> 🔍 **这是一张"模型在哪里最吃力"的热力图**：H200 上需要逐个 case 做反事实分析（换 L2 假设、换 wave 假设、换 traffic 假设、看 pipeline 时序），说明 FlashAttention-3 的 GQA 路径、MoE 的 w1/w2 grouped tiling、GEMM 的 cluster pair 这些地方，**解析式还没有一次成型，是靠人逐个机制钉住的**。这与文档"未解释的误差不授权任何纠正"的纪律一致——他们选择去查机制而不是加修正项——但成本被完整记录在了文件名里。

### 5.6 「883 个 case」在仓库里对不上账

全仓 grep `883` 只命中 SHA256 十六进制串，**没有任何一处以 883 作为 case 计数**。

`configs/evaluation/experiments/kernel_golden_sample_v1.json` 只是一个**分层抽样方案**：每桶 3 个样本、取 minimum / median / maximum 位置，且显式声明选择顺序 `duration_independent_logical_work_then_canonical_case_id`（**按逻辑工作量排序、与实测时长无关**——这是很好的防选择偏差设计）。真实 case 集在 `kernel_dataset/`（LFS，4 个平台各 4 个文件）。

> ⚠️ 结论不是"数字造假"，而是**"883 这个数只能由跑评测重新生成，无法从仓库静态对账"**。对一个强调可复现的 artifact，建议把这 883 个 case 的 id 清单落盘（或至少给出生成命令与随机种子），成本极低。

### 5.7 与 ProtoBridge 的三角关系（三处值得记）

| 维度 | 事实 |
|---|---|
| **接入方式** | git submodule，**只引入 `surrogate/theory/whitebox_surrogate_v2.py` 一个文件**，不引入 ns-3 |
| **pinned commit** | `408d4703`（2026-11-04），**落后 master `e4b5a07` 8 个 commit** |
| **许可证** | 上游 **GPL-2.0-only**，本仓 **Apache-2.0** → 用 submodule + 内容寻址规避 vendoring，`PROVENANCE.md` 明确记录 license SHA256 |

PROVENANCE 里还有一句很硬的话，说明作者完全清楚我在上一篇笔记里挖的那个坑：

> *"Its bundled `fullmesh_bw_bytes_per_us=449890` H200 preset is a **least-squares back-fit to the upstream ns-3 FullMesh sweep**, so **Midlayer does not reuse that value for C500 or 910B**."*

> 🔍 **这等于作者自己承认了 ProtoBridge 的 `fullmesh_bw` 是拟合值**，并主动拒绝把它迁移到自己平台上——这和我上一轮从主仓 `doc/CALIBRATION.md` 读到的 "A surrogate fit to packet simulation" 完全一致。**两个项目在这件事上互相印证，而 AE 分仓那份 `WHITEBOX_SURROGATE.md` 的 "zero fitted constants" 是三方里唯一的异类。**

另外 PROVENANCE 还写明："The Python white-box surrogate loaded here has **no PCIe API**; updating this gitlink does not connect that C++ PCIe engine to Midlayer. Midlayer retains its existing independent PCIe transfer model." —— 说明他们也清楚 GPU↔GPU 与 Host↔Device 两条路径是异构建模，不假装统一。

### 5.8 声明了 7 个平台，验证了 3 个

`configs/hardware/` 有 7 个：`nvidia_a800` / `nvidia_h200` / `nvidia_rtx_pro_5500` / `metax_c500` / `ascend_910b` / **`hygon_bw1100`**（海光 DCU）/ **`intel_agmf039r47`**（Intel Arc Pro）。

有 `microbench/*/references/` 支撑的只有 4 个（a800、h200、c500、910b）。海光与 Intel 是**只有 spec、没有机制测量**的档位。

> 🔍 这与 [[Knowledge/论文分析/推理系统/ProtoBridge LLM-to-Packet 超节点互连仿真 深度技术分析|ProtoBridge]] 的问题**同构**：仓库声明的覆盖面 > 论文验证的覆盖面。区别在于 Uni³Sim 的硬件档位（五级证据成熟度）在结构上就要求"无测量 → 只能是 candidate/unsupported"，**架构上承认了这个落差**；而 ProtoBridge 的声明是无层的。

---

## 六、与 vault 内最相关的 9 篇逐行对比

| 维度 | **Uni³Sim / ArchPrism** | [[Knowledge/论文分析/推理系统/LLMServingSim 2.0 技术分析\|LLMServingSim 2.0]] | [[Knowledge/论文分析/推理系统/Vidur 深度技术分析\|Vidur]] | [[Knowledge/论文分析/推理系统/Charon 统一训练推理仿真器 深度技术分析\|Charon]] | [[Knowledge/论文分析/推理系统/LLM-Emu 技术分析\|LLM-Emu]] | [[Knowledge/论文分析/推理系统/GenZ 深度技术分析\|GenZ]] | [[Knowledge/论文分析/推理系统/ProtoBridge LLM-to-Packet 超节点互连仿真 深度技术分析\|ProtoBridge]] | [[Knowledge/论文分析/推理系统/Frontier 技术分析\|Frontier]] |
|---|---|---|---|---|---|---|---|---|
| 抽象层次 | **算子解析 + 真调度器** | 算子级 + 硬件 | 请求级 | 算子级（图） | 实机回放 | 解析 roofline | 包级（ns-3） | 算子级 |
| 调度保真 | **✅ 真 vLLM v1 / SGLang Scheduler** | 自实现 | 自实现 | 自实现 | 真实运行 | 自实现 | 外包 ASTRA-sim | 自实现 |
| 计算建模 | **两步解析（需求/容量）** | 逐算子拟合 | Lat-BW | 解析+profiling | 真实 | 解析 | 外包 roofline | 算子延时 |
| 通信建模 | **ProtoBridge（submodule）** | Lat-BW | Lat-BW | 解析 | 真实 | Lat-BW | **协议级包交换** | 算子延时 |
| 内存建模 | ⚠️ **论文待发表** | ✅ | △ | △ | 真实 | △ | ✅（Case Study） | ❌ |
| 硬件覆盖 | **3 验证 / 7 声明** | 单平台 | 多 GPU | 多平台 | 单平台 | 多平台 | 4 验证 / 11 声明 | 单平台 |
| 精度（自报） | **7.0\~13.0%（kernel, 883 case）** | **0.95%** | <9% | <5.35% | <5% | 5.82% | 13.8%（代理 13.4%） | — |
| 反拟合纪律 | **⭐⭐⭐⭐⭐（可执行契约）** | — | — | — | — | — | ⭐⭐（文档与代码矛盾） | — |
| 单测 | ❌ **0** | — | — | — | — | — | ✅ 21 个 ns-3 对齐 | — |

**公式化定位**：

> **Uni³Sim = GenZ 的"解析 roofline" + rLLM 的"框架在环" + ProtoBridge 的"协议级通信"，外加一套把证据等级写成代码契约的治理体系。**
>
> 它在精度上不是最好的（LLMServingSim 2.0 的 0.95% 高一个数量级），在包级细节上不如 ProtoBridge，在生态上不如 Chakra/ASTRA-sim。它是**唯一一个同时做到「不重写调度器」「不拟合算子时长」「跨 GPU 与 NPU 用同一套资源公式」的全栈链路**——而这三点恰好是跨硬件平台选型时最需要的。

---

## 七、亮点与局限

### 7.1 亮点

1. **"需求 / 容量" 的分离是干净的抽象。** `t = max_groups Σ(demand/capacity) + C_launch` 一行就统一了 GPU 与 NPU：差别只在资源树怎么建，不在公式。这是我认为本文真正的技术贡献。
2. **调度器在环，且是真的。** 直接实例化 `vllm.v1.core.sched.Scheduler`、SGLang 的 `Req`/`ScheduleBatch`/EAGLE 类，并把虚拟完成时间喂回去。调度保真度不需要自证。
3. **证据分级是可执行的，不是口号。** 五级成熟度 + 四个契约等级 + `src/` 全域 0 处 MAPE + 缺失语义必须 raise + 主动点名 H200 greedy argmax 不支持。
4. **PROVENANCE 的做法应该成为 artifact 的标准**：commit + source SHA256 + license SHA256 + 路径四重钉死，fail closed；并逐项列出仍是占位符的参数。
5. **诚实标注可见**：development-only 的结果在 HTML 报告里会渲染警告；LLMServingSim 基线明确区分"它的 LUT 计算 + 解析网络"与"我们的纯解析计算"，不混淆。
6. **依赖只有 3 个包**（numpy / PyYAML / zstandard），CPU-only 可跑合成样例——对一个 72 万行的模型库来说，这是极强的可安装性。
7. **两个 gap 都有量化锚点**（58.8% 的 TTFT 低估），不是空谈。

### 7.2 局限（编号 + 证据）

1. **内存模型没有论文。** README 原话 "Citation pending public release"。三根支柱缺一根，`memory_path_solver` / `bank_stream_model` / `cache_traffic_sim` 背后的建模假设无法被同行审阅。
2. **A800 / C500 / 910B 的通信 profile 被自己标为 development-only**，而这三个正是论文的评测平台。见 5.4。正文没有任何限定。
3. **72 万行 Python，0 个单测。** 只有 208 个评测脚本做"对测量的验证"。任何重构都没有回归保护。见 5.1。
4. **H200 支持靠 18 个逐 case 诊断脚本钉住**，说明 FA-3 GQA、MoE w1/w2 grouped、GEMM cluster pair 这几处解析式尚未一次成型。见 5.5。
5. **883 case 无法静态对账**，只能重跑评测生成。见 5.6。
6. **论文只有 4 页，大量建模细节只存在于 `docs/` 与代码里**。CAL 体裁决定了它无法自证，读者实质上必须读 artifact 才能判断成立与否——这对 artifact 质量是褒奖，对论文自身的可评审性是缺陷。
7. **无 arXiv 版本**，IEEE 订阅墙外只能读摘要 + artifact。对国内读者尤其不友好。
8. **11% 的机制 loader 已下探到具体 K/M 形状**，白盒的边界比"第一性原理"要窄；引用时需注意含义。见 5.3。
9. **规模上界受限于"单次调用"**：文档明说"Unrelated concurrent kernels, multitenancy, cross-request persisting cache, compression, and sparse skipping require explicit workload/hardware contracts"。多租户干扰与跨请求持久缓存不在覆盖内。
10. **版本绑定极重**：vLLM 0.11.0 / 0.30.0 双契约 + 源码快照 + CANN 8.5.1 + 具体 CPU 平台名（`intel_agmf039r47`）。可用性高，但复现门槛也高。

---

## 八、个人评价

### 8.1 评分

**⭐⭐⭐⭐⭐（5/5，方法论层面）**——如果只看"建模纪律"这一维，这是我读过的 artifacts 里最强的一份。但要把"结论外部效度"单独拉出来打：

| 维度 | 分 | 理由 |
|---|---|---|
| **问题选择** | ⭐⭐⭐⭐⭐ | 两个 gap 都被量化（58.8%），且是全行业真实痛点 |
| **抽象设计** | ⭐⭐⭐⭐⭐ | 需求/容量分离 + 资源组 max 公式，天然跨 GPU/NPU |
| **工程实现** | ⭐⭐⭐⭐ | 72 万行、真调度器在环、3 个依赖；但 0 单测是硬伤 |
| **可复现性** | ⭐⭐⭐⭐ | PROVENANCE/证据分级是标杆；缺 883 case 清单，且数据集在 LFS |
| **实验严谨性** | ⭐⭐⭐⭐ | 报区间不报均值、P90 与 MAPE 分开、主动声明不支持项；但正文漏了 development-only 限定 |
| **结论可信度** | ⭐⭐⭐⭐ | kernel 侧可信；多卡 serving 的通信部分作者自己标为未校验 |

### 8.2 与前面那篇的对照（值得单独说一句）

把 Uni³Sim 和 [[Knowledge/论文分析/推理系统/ProtoBridge LLM-to-Packet 超节点互连仿真 深度技术分析|ProtoBridge]] 放在一起看，会得到一个对**同代 artifact 生态**的判断：

| | ProtoBridge | Uni³Sim |
|---|---|---|
| commit 治理 | 307 commit，300 个是 Claude Code | 5 commit，一次性落地 |
| 测试 | ✅ 21 个 ns-3 对齐测试 | ❌ 0 |
| 文档与代码一致 | ❌ AE 说 "zero fitted constants"，主仓说 "fit to ns-3" | ✅ 文档说 fit 的地方，代码里就写着 fit |
| 自曝不支持 | △ | ✅ 五级证据 + development-only 标记 + HTML 警告 |
| 参数溯源 | 部分 | ✅ 689 份参考 JSON，四重内容寻址 |

> **两个项目出自同一实验室、共享作者、互相是 submodule 依赖，但治理水平差了一个时代。** 我的解读：ProtoBridge 是 2026 年 8 月开工、由 AI 大量生成代码、边写边发论文的产物；Uni³Sim 是 11 月在同一批经验上重建的、把"什么算证据"写成了前置契约的产物——**后者明显吸收了前者的教训**（PROVENANCE 里那句"does not reuse that fitted value"就是直接证据）。
>
> **这可能是本文最值得学的东西：不是某个公式，而是"先定证据规则，再写模型"的工程顺序。**

### 8.3 什么时候该用它

| 场景 | 建议 |
|---|---|
| 跨 NVIDIA / 元芯 / 昇腾做同一 workload 的横向对比 | ✅ **首选**。同一套资源公式 + 真调度器，是它唯一不可替代的能力 |
| 需要 ±1% 的 serving 指标 | ❌ 用 LLMServingSim 2.0（0.95%），本文 kernel 侧 7\~13%、TTFT 上界 21.2% |
| 需要协议级包交换细节（换 scale-up 协议） | ❌ 用 ProtoBridge 本体（但它只对 H200 有 profile） |
| 单卡 / TP1 的 kernel 瓶颈定位 | ✅ 推荐，且能用 `--interactive-report` 直接出 HTML 泳道图 |
| 多卡 TP2/EP2 的绝对延迟结论 | ⚠️ **谨慎**：通信参数是 development-only，看报告里的警告标记 |
| 训练场景 | ❌ 未覆盖（Charon 覆盖） |
| 内存/存储层级设计 | ⚠️ 内存模型的论文还没发，只有代码 |
| 多租户 / 干扰分析 | ❌ 文档明确不在覆盖内 |

---

## 九、参考

- **论文**：Xinhao Yang, Yu Zhu, Tianyu Liao, Tongxin Xie, Zhenhua Zhu, Yu Wang, "When Kernel Meets System: Chip-to-System Modeling across AI Hardware for LLM Serving", *IEEE Computer Architecture Letters*, 2026, pp. 1–4. [DOI 10.1109/LCA.2026.3752142](https://doi.org/10.1109/LCA.2026.3752142)
- **仓库**：[github.com/thu-nics/uni3sim](https://github.com/thu-nics/uni3sim)（Apache-2.0；commit `5` 个，创建 2026-11-11，push 2026-11-24）
- **项目页**：[thu-nics.github.io/uni3sim-website](https://thu-nics.github.io/uni3sim-website/)
- **实验室**：[NICS-EFC Lab of Tsinghua University](https://nicsefc.ee.tsinghua.edu.cn/)
- **本文引用的关键文件**：
  - `docs/kernel_performance_model.md`（679 行）— 两步法、证据五级、反拟合宪法
  - `docs/serving_system.md`（478 行）— 双轨时间线、框架在环、LLMServingSim 基线
  - `src/kernel/hardware_spec.py:4-5` — `t = max over groups(sum demand/capacity) + C_launch`
  - `src/serving/backend/vllm.py` docstring — 真 `vllm.v1.core.sched.Scheduler` 实例化
  - `src/kernel/predictors/protobridge/PROVENANCE.md` — 四重内容寻址 + development-only 声明
  - `src/kernel/predictors/protobridge/upstream.py` — fail-closed 加载器（158 行）
  - `src/kernel/ascend_910b_mechanism_loaders.py`（9,728 行）— 50 个机制 loader
  - `microbench/*/references/*.json` — 689 份机制微基准参考
  - `configs/evaluation/experiments/kernel_golden_sample_v1.json` — 与时长无关的分层抽样方案
  - `evaluation/` — 208 个评测脚本 / 141,167 行
- **上游依赖**：[ProtoBridge](https://github.com/Hazuyuki/ProtoBridge)（GPL-2.0-only，pinned `408d4703`，落后 master 8 个 commit）
- **相关工作**：rLLM（ASPLOS'27, [10.1145/3845814.3850087](https://doi.org/10.1145/3845814.3850087)）、LLMServingSim、Vidur、Charon、GenZ

### 相关笔记

- [[Knowledge/论文分析/推理系统/ProtoBridge LLM-to-Packet 超节点互连仿真 深度技术分析]] — 本项目的通信支柱；同一实验室，本文以其为 submodule
- [[Knowledge/论文分析/推理系统/LLMServingSim 2.0 技术分析]] — 精度标杆（0.95%），本文的独立对比基线
- [[Knowledge/论文分析/推理系统/Vidur 深度技术分析]] — 请求级 serving 仿真的对标物（自实现调度）
- [[Knowledge/论文分析/推理系统/LLM-Emu 技术分析]] — "真实运行"路线；与本文的"真调度器 + 虚拟执行"互补
- [[Knowledge/论文分析/推理系统/Charon 统一训练推理仿真器 深度技术分析]] — 训练侧的统一仿真，本文只覆盖推理
- [[Knowledge/论文分析/推理系统/GenZ 深度技术分析]] — 解析 roofline 的前作，本文把它扩展成多资源组
- [[Knowledge/论文分析/推理系统/Frontier 技术分析]] — 算子级精细化仿真的另一条路
- [[Knowledge/论文分析/推理系统/LLM推理系统深度综述]] — 本文在整个 serving 仿真谱系里的位置（补上"芯片到系统"这一维）
- [[Knowledge/论文分析/芯片建模/BookSim 2.0 技术分析]] — 本文通信模型的上游上游（NoC 级）
