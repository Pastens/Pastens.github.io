---
tags:
  - 论文分析
  - llm-serving
  - 互连网络
  - 性能仿真
  - ns-3
  - 超级节点
  - 协议建模
  - 代码核验
  - 清华
  - hpca
arxiv: 2611.30191
authors: Yu Zhu, Xinhao Yang, Zhaoshi Li, Baodong Wu, Boxun Li, Wenxue Li, Guohao Dai, Hongyang Jia, Shuwen Deng, Huazhong Yang, Yuan Xie, Zhenhua Zhu, Yu Wang
institutions: 清华大学, 沐曦 MetaX, 无问芯穹 Infinigence-AI, 香港科技大学, 上海交通大学
source: https://github.com/Hazuyuki/ProtoBridge
created: 2026-11-28
updated: 2026-11-30
rating: ⭐⭐⭐⭐（工程实现与可复现性 ⭐⭐⭐⭐⭐ / 结论置信度 ⭐⭐⭐）
venue: HPCA 2027
open_source: true（主仓库 Hazuyuki/ProtoBridge ★5 + 评审制品 Hazuyuki/ProtoBridge-AE，含 SHA256 清单与逐图复现脚本）
---

# ProtoBridge：把协议效应显式化的 LLM-to-Packet 超节点互连仿真（Making Protocol Effects Explicit: LLM-to-Packet Simulation for Superpod Interconnect Exploration）

## 一、论文概览

| 属性 | 内容 |
|------|------|
| **标题** | Making Protocol Effects Explicit: LLM-to-Packet Simulation for Superpod Interconnect Exploration |
| **机构** | 清华大学（集成纳电子学/电子系）· 沐曦 MetaX · 无问芯穹 Infinigence-AI · 香港科技大学 · 上海交通大学 |
| **作者** | Yu Zhu, Xinhao Yang, Zhaoshi Li, Baodong Wu, Boxun Li, Wenxue Li, Guohao Dai, Hongyang Jia, Shuwen Deng, Huazhong Yang, Yuan Xie, Zhenhua Zhu, Yu Wang（通讯：zhuzhenhua@mail.tsinghua.edu.cn / yu-wang@tsinghua.edu.cn） |
| **发表** | **HPCA 2027**（15 页，18 图） |
| **arXiv** | [2611.30191](https://arxiv.org/abs/2611.30191)（v1: 2026-11-23） |
| **分类** | cs.AR |
| **关键词** | 超节点互连、scale-up 协议、packet-level 仿真、ns-3、设计空间探索、代理模型 |
| **代码** | ✅ [Hazuyuki/ProtoBridge](https://github.com/Hazuyuki/ProtoBridge)（ns-3 fork，含 `src/gpu-cluster` 模块 148 文件）+ [Hazuyuki/ProtoBridge-AE](https://github.com/Hazuyuki/ProtoBridge-AE)（HPCA 2027 artifact，含逐图复现脚本与 provenance） |
| **评分** | ⭐⭐⭐⭐ — 抽象分层是真贡献，可复现性罕见地好；但两个 Case Study 的结论幅度普遍落在作者自己的误差棒之内 |

### 一句话总结

ProtoBridge 在 ns-3 之上插了两层抽象——**OTP（Operation-to-Packet，把一次通信算子拆成"传输-依赖图"）** 与 **PEX（Packet-Execution，把流控/FEC/重传/拥塞这些跨协议共享的包级机制集中实现一次）**——从而让「换一个 scale-up 协议」从"重写几千行 ns-3 代码"降级为"改一个 50 行配置文件"，再用一个从这两层参数直接推导出的**解析代理模型**把单算子求值从秒级压到微秒级，最后用「代理扫全空间 → 前 15% 用真仿真精算」的流程在千卡量级上做互连设计空间探索。

> 📌 **2026-11-30 增补**：新增 [第九章 · 代码级核验](#九代码级核验主仓-vs-ae-仓)——对主仓与 AE 仓做了完整克隆、全仓 grep 与本地实测。该章修正了本文 5 处表述（5.13 的 commit 日期、两仓关系、20.5 µs 的含义、白盒代理的边界、13.4% 的拆解），并给出三条新证据：**两仓已分叉**（`sue-200g.profile` 只在 AE）、**AE 的 "zero fitted constants" 与主仓 `CALIBRATION.md` 直接矛盾**、**代理实测 3.11\~304 µs/call 而非固定 20.5 µs**。

### 核心贡献（论文自述四条）

1. **抽象分层**：把"协议定义的包交换与完成语义"（OTP）与"共享的包执行机制"（PEX）分离，在统一的 packet-level 基底上显式暴露协议效应；
2. **实现 ProtoBridge**：ns-3 上的 LLM-to-packet 仿真器，H200 NVLink4 **17.8%**、C500 MetaXLink **10.3%**、NVL72 **1.76%** 的平均精度；
3. **协议定义的代理模型**：把 OTP 传输语义与 PEX 机制交互逐步复合，MAPE 从延迟-带宽模型的 **55.7%** 降到 **11.8%**，单算子求值从 **2.38\~75.70 s** 降到 **20.5 µs**；
4. **surrogate-to-simulator 评估流程**：跨拓扑/链路技术/协议配置探索 **38,232** 个超节点设计点（论文称"一小时"），并用它分析**scale-up 内存池**与**CPO 全光互连**两个新兴设计。

### 我的一句话定位（非论文自述）

> **ProtoBridge = ASTRA-sim 的"系统层调度" + ns-3 的"包级时序" + 一层协议无关的 OTP 配置界面 + 一个把 PEX 机制写成闭式项的解析代理。它真正卖的不是精度（17.8% 在同类里只是中游），而是"横向可比"——同一套基底、同一套标定，第 2 个协议只要 50 行配置。**

---

## 二、研究背景：为什么现有两条路都不够

### 2.1 延迟-带宽（Lat-BW）模型的失效

Lat-BW 模型把事情写成 `L = startup + bytes / BW_eff`。论文给了三个失效证据：

| 证据 | 数值 | 含义 |
|------|------|------|
| 8×H200 上 256 MB AllReduce | 低估 **38.6%** | 大消息下流控/FEC/重传的累积效应完全不在模型里 |
| 同一数据量换协议配置（Fig. 1b） | 延迟差异无法表达 | Lat-BW 对"协议选择"这一维**零敏感** |
| 通信占 decode 时间比例 | GLM-5.2 上 **32.4%** | 通信误差会按此比例传导到 TPOT/TGS |

第三行是本文全部动机的量化基础，也是我后面做误差传导审计的抓手。

### 2.2 ns-3 类包级仿真的失效

论文给了两个数：

- **单算子 2.38\~75.70 s**；
- **一次端到端 LLM serving 配置调用 7,869\~24,252 个算子**。

两者相乘 → 单个 serving 配置需要 **5.2 小时 \~ 21 天**。这就把"用包级仿真做设计空间搜索"彻底否掉了。

> 🔍 **我的核算**：2.38 s ÷ 20.5 µs = **1.16×10⁵×**；75.70 s ÷ 20.5 µs = **3.69×10⁶×**。摘要里只说"降到 20.5 µs"，没给倍数——这个倍数是本文最夸张的数字（10⁵\~10⁶ 量级），值得写出来。

### 2.3 真正的三难

```mermaid
flowchart LR
    A["精度<br/>要包级时序才能抓住拥塞/FEC/重传"] --> D{"superpod 互连设计空间探索"}
    B["速度<br/>要小时级扫完数万设计点"] --> D
    C["可比性<br/>要同一基底跑 NVLink / UB / MetaXLink / SUE"] --> D
    D --> E["ProtoBridge 的答案"]
    E --> E1["OTP 层：协议差异 = 配置"]
    E --> E2["PEX 层：机制共享，实现一次"]
    E --> E3["Surrogate：机制写成闭式项"]
```

论文用 Table I 把自己和 ASTRA-sim / BookSim / DICE / ns-3-UB / HARQ 做了 5 维占位对比，只有 ProtoBridge 在 "LLM Serving / Op-to-Pkt / Exec Mechanisms / Reusable Protocol" 四项全 ✓（ASTRA-sim 在 Op-to-Pkt 是 ✓、其余 △ 或 –；BookSim 与 DICE 只有 Exec Mechanisms）。这个表是本文最有说服力的定位方式——**它不声称精度最高，只声称覆盖面最全**。

---

## 三、技术方法：OTP + PEX + Surrogate

### 3.1 总架构

```mermaid
flowchart TB
    IN["输入三件套<br/>① LLM 通信算子<br/>② scale-up 协议配置<br/>③ 互连硬件配置"]
    subgraph OTP["OTP 层（协议相关）"]
      O1["传输-依赖图<br/>ACTION / WAIT / DELAY / COMPLETE"]
      O2["分组包化<br/>header + payload"]
      O3["完成语义<br/>Delivery / Response / ACK"]
    end
    subgraph PEX["PEX 层（协议无关，共享）"]
      P1["Credit 流控 + 发送队列"]
      P2["包喷洒 + 目的端重排缓冲"]
      P3["交换机路由/仲裁/队列"]
      P4["链路误码模型 + FEC(N,K,T)"]
      P5["LLR / SACK / GBN 重传 + 源端 reload"]
    end
    NS3["ns-3 离散事件引擎<br/>NetDevice / Link / Switch"]
    OUT["输出：算子完成时间（µs）"]
    IN --> OTP --> PEX --> NS3 --> OUT
    NS3 -. 到达事件 .-> PEX -. 更新 WAIT .-> OTP
```

这张图对应论文 Fig. 2/3/4。关键点是**两个方向的回调**：OTP 往下发包，ns-3 的到达事件往上经 PEX 回到 OTP，OTP 用到达事件判定 WAIT 是否满足、下一个 transfer 能否启动。所以"完成语义"（data delivery vs request-response vs ack）这件事被显式建模了——这正是 NVLink 的 send-complete 与 UB/内存语义的 read-complete 之间无法用 Lat-BW 表达的那部分。

### 3.2 OTP 层：把"协议"压成一张图

OTP 的核心数据结构是一个 **transfer-dependency graph**。每次通信算子 → 若个子图，每个子图四类节点：

| 节点 | 语义 | 配置来源（Table II） |
|------|------|---------------------|
| **ACTION** | 包化并发出一次 transfer | transaction/action 类型、源/目的、包类型、有效字节与期望返回字节、header 字节、payload 字节 |
| **WAIT** | 等待某数据/响应/ACK | 完成规则（Delivery / Response / Ack） |
| **DELAY** | 插入协议固定延迟 | 本地时序（startup + 每步处理） |
| **COMPLETE** | 算子结束，记录时间戳 | — |

有向边定义节点依赖。运行时（Algorithm 1）就是一个"依赖满足即就绪"的图执行器：

1. 初始 ACTION 就绪 → 按协议包化 → 逐包交给 PEX；
2. 包经 ns-3 传播；
3. 到达事件回灌 PEX → 更新 WAIT；
4. DELAY 插入固定延迟；
5. COMPLETE 就绪 → 记录当前仿真时刻为算子完成时间。

**这个设计的价值在于"协议差异只出现在参数里"**：NVLink 与 UB 在论文 Fig. 4 的对比中，header 8 B vs 16 B、payload 120 B vs 112 B、完成语义 Delivery vs Response、FEC {528,514,7} vs {576,514,31}、其余（credit 流控、SACK）完全相同。我在 AE 仓库里核对了这个说法：

> 🔍 **我核对的证据**：`configs/protocol_profiles/sue-200g.profile` 确实**正好 50 行**（含注释与空行），只改 OTP 参数（`StartupDelayLL/LL128/SIMPLE`、`fecN/fecK/fecT`、`vcCredits`、`llrMode`）就实现了一个新协议 SUE，而论文给出对照：**SUE-Sim 为同一个协议往 ns-3 里加了约 9k 行代码**。50 行 vs 9,000 行 ≈ **180×** 的实现代价差。这是全文我最认可的一个数字，因为它是可机械验证的。

### 3.3 PEX 层：五个共享机制及其耦合

PEX 实现的是"多个机制作用在同一个包上"的执行路径（论文 Fig. 5 的 8 步）：

```
① credit 检查准入 → ② 包喷洒多路径 → ③ 交换机路由/仲裁/排队
→ ④ 链路误码注入 → ⑤ 目的端 FEC 纠错 → ⑥ 不可纠则 NACK
→ ⑦ LLR 缓冲命中则链路级重传，未命中则 ⑧ 源端从 HBM reload 并重发
```

关键公式（论文 Eq. 3–9）：

**credit 压力**——链路要持续打满，需要 `C_bdp = BW_link · T_creditRTT / B_packet` 个 credit。当 `C < C_bdp` 时链路会空转：

$$\Phi_{credit} = \max\left(1,\ \frac{C_{bdp}}{C}\right)$$

**FEC 线膨胀**——RS 码 `(N, K, T)` 只作用在比例 `f_l` 的字节上：

$$\Phi_{fec} = 1 + f_l\left(\frac{N}{K}-1\right)$$

**重传期望**——先算 codeword 不可纠概率 `p_cw = Pr[X > T]`，`X ~ Binomial(N, p_s)`，`p_s = 1-(1-b)^{10}`（10-bit symbol）；包含 `Q` 个 codeword 时 `p_u = 1-(1-p_cw)^Q`；一步 transfer 的延迟由"需要最多次尝试的那个包"决定：

$$E[A_{max}] = \sum_{r=0}^{\infty}\left[1-(1-p_u^{r})^{P}\right]$$

SACK 只重发失败包：`T_retx,SACK = k_a · (T_serial/P) · (E[A_max]-1)`；GBN 从失败位置起重发整个窗口，窗口 `W = min(C, C_bdp, P)`，期望重发 `(W+1)/2` 个包。

**重传缓冲缺失**——缓冲只能放 `C_buf = ⌊B_buf/B_packet⌋` 个副本，而调度需要保留 `R` 个：

$$m = \max\left(0,\ 1-\frac{C_{buf}}{R}\right)$$

`m·E_retry` 个包需要从源端 HBM 重新读取，每次 `L_src + B_packet/BW_src`。**这一步把"重传"变成了"内存访问"**——这是 ProtoBridge 里我最欣赏的一个建模细节，因为真实系统里 retry-buffer miss 的代价正是 HBM 往返而不是链路往返。

**共享资源争用**——沿用 max-min 速率分配，竞争流占据瓶颈带宽比例 `ρ_eff`，则 `Φ_share = 1/(1-ρ_eff)`。

### 3.4 Surrogate：把 PEX 机制写成六个乘性因子

代理模型的全部内容就是一条式子（Eq. 1）：

$$L_b = S_p + k_a T_{fixed} + k_a\, T_{serial}\, \Phi_{credit} \Phi_{fec} \Phi_{share} + T_{retx} + T_{reload} + T_{fec,lat}$$

| 项 | 含义 | 参数来源 |
|----|------|---------|
| `S_p` | 协议启动延迟 | OTP 配置 / 平台标定 |
| `k_a` | 集合算法 transfer 步数 | 算法 + 参与者数 |
| `T_fixed` | 每步传播/交换流水延迟 | 硬件配置 |
| `T_serial = B_step / BW_eff` | 每步串行化时间 | OTP 参数 + 标定 |
| `Φ_credit` | credit 压力 | `C` vs `C_bdp` |
| `Φ_fec` | FEC 线膨胀 | `(N,K,f_l)` |
| `Φ_share` | 共享争用 | `ρ_eff` |
| `T_retx` | 期望重传 | Eq. 7/8 |
| `T_reload` | retry-buffer miss 的源端读取 | Eq. 9 |
| `T_fec,lat` | FEC 编解码流水延迟 | 配置 |

**这是一个"白盒代理"，不是拟合模型**。它的每个因子都能追溯到论文 Section III 的一个机制——这一点在对比 RF/XGBoost/MLP 时体现为泛化能力（见 4.5）。

### 3.5 surrogate-to-simulator 评估流

```mermaid
flowchart LR
    W["LLM workload<br/>DeepSeek-V3 / GLM-5.2 / Qwen3-235B"] --> HC["硬件+互连+协议配置空间"]
    HC --> S["Surrogate 全量扫<br/>20.5 µs/算子"]
    S --> R["按 interactivity 与 TGS 排序"]
    R --> T["取并集前 15%"]
    T --> P["ProtoBridge 包级精算<br/>2.38~75.70 s/算子"]
    W --> P
    P --> O["Pareto 前沿 + 设计洞察"]
    S -.ASTRA-sim 系统层调度<br/>计算/显存/通信依赖与重叠.-> O
```

注意流程里有两个**寄生依赖**：
1. 系统层调度复用 **ASTRA-sim** 的系统模型（计算用 roofline，可选换 Accel-sim/GPGPU-sim），意味着"计算侧精度"不由本文负责；
2. 代理模型与 ProtoBridge **共享同一份协议配置**（`fecN/fecK/fecT`、`fecEncodeLatencyNs` 等），这是它能对得上的原因，也是我下面要审的"自指验证"问题的来源。

---

## 四、实验评估（含我补算的误差列）

### 4.1 精度评估设置（Table III）

| 参考平台 | 互连 | 负载 | 参考数据来源 |
|---------|------|------|-------------|
| H200 | 8 GPU，NVLink4/NVSwitch，18 lanes/GPU，200 Gb/s per GPU-plane | 18 类 NCCL 集合操作，1 KB\~1 GB | **自测硬件** |
| C500 (MetaX) | 4 GPU 直连 full-mesh；8 GPU 分两个 4-GPU 域 + PCIe 5.0 host path | MCCL 集合操作，1 KB\~2 GB | **自测硬件** |
| NVL72 | 72 GPU，18 NVSwitch plane，400 Gb/s per GPU-plane | NCCL AllReduce，512 MB\~8 GB | **CoreWeave 公开 NCCL 基准**（ref [37]） |
| ns-3-UB | 64 NPU，8×8 二维 full-mesh，448 Gb/s | 1 KB\~1 GB 集合操作 | **官方 ns-3-UB 模拟器** |

仿真平台：单核 Xeon Platinum 8358 @2.6 GHz；代理单线程，ProtoBridge 8 并行 worker。

> ⚠️ 这张表本身没问题，但**四个"参考"里只有两个是硬件实测**。这一点论文正文表述清楚（"on NVL72 with open-source data"、"the official ns-3-UB simulator supplies the UB results"），但摘要把 4 个数字并排放在一起，读者极易误读。详见 5.4。

### 4.2 总体精度 + 🔍 我重画的逐配置误差表

论文只给了平台均值。我从 AE 的 `artifacts/paper/figures/fidelity-summary.json` 里取出了**每个配置的 MAPE**（论文没有给这张表），整理如下：

**H200（21 个配置，硬件实测参考）** 🔍 本列论文未给

| 集合 | 协议 | MAPE | | 集合 | 协议 | MAPE |
|------|------|-----:|--|------|------|-----:|
| Ring AR | SIMPLE | **6.54%** | | Ring A2A | SIMPLE | 11.68% |
| Ring AR | LL128 | 9.36% | | Ring A2A | LL | 13.01% |
| Ring AR | LL | 20.46% | | Ring A2A | LL128 | **28.74%** |
| Tree AR | LL | **7.12%** | | Tree A2A | LL | 13.26% |
| Tree AR | LL128 | 16.69% | | Tree A2A | LL128 | 19.89% |
| Tree AR | SIMPLE | **27.56%** | | Tree A2A | SIMPLE | **28.79%** |
| Ring AG | LL128 | 11.18% | | CollNetDirect A2A | SIMPLE | 11.39% |
| Ring AG | SIMPLE | 13.18% | | CollNetDirect A2A | LL | 25.13% |
| Ring AG | LL | 25.03% | | CollNetDirect A2A | LL128 | **30.90%** |
| | | | | CollNetChain A2A | SIMPLE | 12.82% |
| | | | | CollNetChain A2A | LL128 | 15.85% |
| | | | | CollNetChain A2A | LL | 24.34% |

> 🔍 **我的重算结论**：H200 的 21 个配置误差跨度 **6.54% \~ 30.90%（4.7 倍）**，中位数 13.26%，均值 17.76%。摘要引用的 17.8% 是**均值**，比中位数高 4.5 个百分点——说明分布是右偏的，少数几个 AllToAll/CollNet 配置把均值拉高了。按集合族分组：AllReduce 均值 14.6%，AllGather 16.5%，**AllToAll 19.7%**。**误差最大的一族恰好是 MoE 最依赖的那一族**（EP AllToAll），这是论文没有点出来的。

**C500（8 个配置）与 NVL72/UB** 🔍 本列论文未给

| 平台 | 配置 | MAPE | 平台 | 配置 | MAPE |
|------|------|-----:|------|------|-----:|
| C500 | alltoall-8gpu | **3.86%** | C500 | reducescatter-8gpu | 5.12% |
| C500 | alltoall-4gpu | 8.92% | C500 | reducescatter-4gpu | 11.09% |
| C500 | allreduce-4gpu | 11.46% | C500 | allreduce-8gpu | 11.52% |
| C500 | allgather-4gpu | 11.95% | C500 | allgather-8gpu | **18.73%** |
| NVL72 | coreweave-allreduce | **1.76%（唯一配置）** | UB | allreduce | 0.65% |
| UB | allgather | 0.89% | UB | reducescatter | 0.89% |
| UB | **alltoall** | **8.65%** | | | |

> 🔍 **34 个配置的合并统计**：均值 **13.78%**、中位数 **11.81%**、最大值 **30.90%**、参考点 **478** 个。
> 🔍 **这两个数很关键**：论文摘要里的 **11.8%** 恰好等于这 34 个配置的**中位数**（11.8146%），而 Section V-C 里的 **13.4%** 是另一套 860 配置实验的**均值**。同一篇论文里"MAPE"出现了两套集合、两种统计量，读者无法对齐。详见 5.2。

### 4.3 协议效应：本文最有价值的单组数字

UB AllToAll 是全文最能体现"协议效应不可忽略"的场景——在 8×8 二维 full-mesh 上，AllToAll 要穿过中间 NPU，产生严重争用：

| 方案 | UB AllToAll MAPE | 失效原因 |
|------|-----------------:|---------|
| ASTRA-sim **analytical** backend | **68.59%** | 把多跳路径近似成全连接 |
| ASTRA-sim **HTSim** backend | **56.96%** | 建了 2D-mesh 但用 DCQCN 流控 |
| ASTRA-sim **ns-3** backend | **75.35%** | 同上，DCQCN ≠ UB credit 流控 |
| **ProtoBridge** | **8.65%** | credit 流控 + 争用都在共享 PEX 层 |

**这张表是本文存在的理由。** 注意 ns-3 backend 比 analytical backend **更差**（75% vs 69%）——这是"更细的仿真 + 错误的机制"的经典失败，也是对"包级仿真天然更准"这一直觉的反驳。作者用同一段代码基底只换配置就把误差从 75% 压到 8.65%，这是论文方法论的直接证据。

配套消融（Fig. 10c，4 MB Tree AllReduce，BER 1e-8，50 GB/s 竞争流量）：

| 配置 | 误差 |
|------|-----:|
| 无 PEX 机制仿真 | **最高 82%** |
| 全 PEX 机制 | 见 4.2 |

### 4.4 Surrogate 保真度

| 模型 | MAPE | 全局排序准确率 | within-task 排序 | 需要仿真多少候选才能找到最优 |
|------|-----:|---------------:|-----------------:|---------------------------:|
| 延迟-带宽模型 | 60.59% | 92.61% | n/a（无法区分协议选择） | **99.2%** |
| RF（200 树） | 30.73% | 91.17% | 80.18% | — |
| XGBoost（300×depth6） | 38.44% | 92.31% | 83.78% | — |
| MLP（64/32） | 18.29% | 93.28% | 78.38% | — |
| **Surrogate** | **13.43%** | **96.70%** | **94.23%** | **31.6%** |
| 平凡基线（只按消息大小） | n/a | **95.21%** | n/a | — |

> 🔍 上表的 MAPE 与排序列来自 AE `fig12/plotdata_panel_a.csv`（682 配置训练 / 167 配置测试的分组留出）。
> ⚠️ **三个不同的"排序准确率"口径**：论文正文的 **87.8%** 是"三个 seed 全齐的 814 配置、29,799 对 within-task 比较"（26,150 对正确）；上表 within-task 94.23% 只有 104 对；全局 96.70% 是 13,680 对。三个数都对，但混在一起没法比。
> 🔍 **我注意到但论文没说的**：**平凡基线（只按消息大小排序）在全局排序上已经 95.21%，只比 surrogate 的 96.70% 低 1.5 个百分点。** 论文正文完全没有提到这个基线。surrogate 的真实优势在 within-task（94.2% vs RF 80.2%）——也就是"在同一个任务内辨别不同协议配置"的能力，而那才是本文声称解决的问题。这其实是对论文有利的解读，但作者没写。

跨任务泛化（Fig. 12b）：留出一整个集合算法/GPU 数/误码区间不训练，ML 基线精度显著掉，surrogate 基本不掉。**这是白盒模型的应有表现，也是它相对 RF/XGB/MLP 的真正优势——不是精度，是外推。**

### 4.5 端到端验证 vs SimAI（DeepSeek-V3）🔍 我补的逐配置表

论文给了三个均值（TTFT 4.54%、TPOT 7.89%、TGS 6.84%），我把 AE 的 `simai/e2e.csv` 九个配置全列出来：

| TP | batch | TTFT APE | TPOT APE | TGS APE | surrogate TPOT | SimAI TPOT |
|---:|------:|---------:|---------:|--------:|---------------:|-----------:|
| 8 | 8 | 4.30% | **0.57%** | 2.61% | 13.51 ms | 13.43 ms |
| 8 | 32 | 4.31% | **0.52%** | 2.69% | 51.25 ms | 50.99 ms |
| 8 | 64 | 4.31% | **0.38%** | 3.02% | 101.71 ms | 102.10 ms |
| 16 | 8 | 4.58% | 17.94% | 11.18% | 13.58 ms | 16.54 ms |
| 16 | 32 | 4.59% | 5.14% | 5.03% | 51.32 ms | 54.10 ms |
| 16 | 64 | 4.59% | **0.38%** | 3.22% | 101.84 ms | 102.22 ms |
| 32 | 8 | 4.72% | **34.28%** | 22.65% | 13.64 ms | 20.75 ms |
| 32 | 32 | 4.73% | 11.67% | 7.95% | 51.50 ms | 58.31 ms |
| 32 | 64 | 4.73% | **0.12%** | 3.22% | 102.16 ms | 102.28 ms |

> 🔍 **两个"常数即证据"的观察**（论文都没写）：
>
> 1. **TTFT 的 APE 只由 TP 决定，与 batch 完全无关**：TP=8 是 4.30/4.31/4.31，TP=16 是 4.58/4.59/4.59，TP=32 是 4.72/4.73/4.73。三个 batch 之间差 0.01 个百分点。这说明 surrogate 与 SimAI 在 prefill 上存在一个**确定性的、只随 TP 数变化的乘性偏差**（约 4.3\~4.7%，surrogate 系统性偏低）。这不是随机误差，是一个结构性建模差异（几乎肯定出在 startup 项与 TP 相关的步数上）。**结论：4.54% 这个"端到端 MAPE"其实是一个已知方向的系统偏差，而不是噪声。**
> 2. **TPOT 的 APE 与"通信占 decode 的比例"严格单调**：同一 TP 内 batch 越大误差越小（TP=32：34.28% → 11.67% → 0.12%），因为 batch 增大后 decode 从通信受限转向计算/KV 受限，通信误差被稀释。**这直接把"7.89% 的端到端 MAPE"解释清楚了：它是九个配置的算术平均，里面混了一个 34.28% 的坏点和一个 0.12% 的好点。**
> 3. **最有价值的坏点**：TP=32、batch=8 时 surrogate 给 13.64 ms 而 SimAI 给 20.75 ms——**低估 34%**。这是"高 TP 度 + 小 batch"这一 regime，而它恰好是**千卡超节点上最常见 decode 配置**（大 TP 摊薄权重、小 batch 保延迟）。论文把这 9 个配置平均成一个 7.89% 就收尾了，没讨论这个 regime。

---

## 五、我做的增量审计（本篇的核心增量）

> 本节每一条都是论文正文没有的内容。AE 仓库（`artifacts/paper/REPORT.md`、`results.csv`、`RISKS.md`）提供了可核验的中间结果，使这些审计成为可能——这在 HPCA 类论文里并不常见，值得先肯定。

### 5.1 一处可机器核验的错误：MLP 基线 28.3% → 实际 18.29%

AE 的 `results.csv` 是一张"论文数值 vs 复现值 vs 是否吻合"的对照表，25 行里 **24 行 `matches_printed_precision = True`，唯一一行 `False`** 是：

| measurement | paper | measured | matches |
|---|---:|---:|:---:|
| Fig. 12(a) MLP MAPE (%) | **28.3** | **18.29** | **False** |

AE 的 `REPORT.md` 自己也写明了："The MLP bar in Fig. 12(a) is approximately 18.4% and the manuscript text gives 28.3%."

**后果**：论文 4.4 节与摘要隐含的"解析代理显著优于三个学习基线"这一叙事，实际差距是

- 按论文正文：surrogate 13.4% vs MLP **28.3%** → 优势 **2.11×**
- 按图中真实数值：surrogate 13.4% vs MLP **18.3%** → 优势 **1.36×**

而 XGBoost（38.4%）和 RF（30.7%）本身就比 MLP 差，所以"学习基线"这一组里真正有竞争力的只有 MLP。**改正之后，"白盒代理明显优于黑盒学习"这个结论从 2.1 倍缩到 1.4 倍**，仍然成立（且外推能力优势是真实的），但幅度小了一半。这是论文里唯一一处被自己的 artifact 抓到的数值错误，恰好落在最有利于作者的基线上。

### 5.2 摘要的 "55.7% → 11.8%" 口径不可溯源

摘要写："reduces the MAPE from 55.7% of latency-bandwidth models to 11.8%"。我在 AE 全部公开产物里检索，**找不到 55.7% 这个数**。能对上的候选有三个：

| 候选值 | 来源 | 与 11.8% 是否同一集合 |
|-------:|------|---------------------|
| 60.59% | Fig. 12(a) 延迟-带宽模型（860 配置分组留出） | 否（对应 13.43%） |
| 49.53% | 34 配置的延迟-带宽模型**均值** | 是（但对应均值 13.78%） |
| 40.62% | 34 配置的延迟-带宽模型**中位数** | 是（对应中位数 **11.81%**） |

而 **11.8% 精确等于 34 配置 ProtoBridge 误差的中位数**（11.8146%）。所以这句摘要最可能的构成是"**11.8 = 中位数，55.7 = 某个未公开的集合/统计量**"——两个不同口径的数被配成一对。**这不是造假，是口径事故**；但它让摘要里唯一那句"相对改进倍数"（约 4.7×）无法被读者验证。

> 建议的正确写法："在 34 个配置上，代理把延迟-带宽模型的中位误差从 40.6% 降到 11.8%（均值 49.5% → 13.8%）；在 860 配置的分组留出实验里从 60.6% 降到 13.4%。"

### 5.3 误差棒 vs 效应量：Table V 的三个 TPOT 结论里有两个落在噪声里

这是我认为**最重要**的一条。做法：把论文自己的鲁棒性实验和它自己的结论幅度放在一张表里。

论文 6.2 节最后一句："Under 10% communication timing noise, the CPO ranking is unchanged and the **TTFT and TPOT changes are below 5.3%**."

Table V 的结论幅度：

| 模型 | TTFT 变化 | TPOT 变化 | vs 论文自报的 5.3% 噪声带 |
|------|----------:|----------:|--------------------------|
| DeepSeek-V3 | −0.43% | **−2.95%** | ⚠️ **小于噪声带** |
| GLM-5.2 | −7.59% | **−9.36%** | ✅ 超过噪声带 |
| Qwen3-235B | −0.64% | **+2.50%** | ⚠️ **小于噪声带** |

也就是说：**论文自己的敏感性实验告诉你"±10% 的通信时序噪声就能让 TPOT 变化 5.3%"，而它报告的 DeepSeek-V3（−2.95%）与 Qwen3-235B（+2.50%）的 TPOT 变化幅度只有该噪声带的一半。** 这两个结论在论文自身的精度框架内不可分辨。

第二重交叉验证（用论文自己的 32.4%）：

> 通信占 GLM-5.2 decode 时间的 32.4%（论文 Section I 给的数）。一阶误差传导：`TPOT 相对误差 ≈ 0.324 × 通信延迟相对误差`。
> - 用 H200 的 17.8%：0.324 × 17.8% = **5.8%**
> - 用 C500 的 10.3%：0.324 × 10.3% = **3.3%**
>
> DeepSeek-V3 的 −2.95% 与 Qwen3 的 +2.50% 都落在这个传导误差之内。

**必须给出的反方论证**：如果 surrogate 的误差在 O/E 与 CPO 两个配置之间是**共模**的（同一个 startup 偏差、同一个 `Φ_credit` 近似），那么两者相减时偏差会抵消，差值可比绝对值精确得多。这在实践中确实会发生。**但论文没有做这个论证**——而它自己的逐配置误差表（6.5%\~30.9%，随消息大小与协议剧烈变化）恰恰说明误差是**强共模不成立**的：O/E 与 CPO 之间改变了拓扑类（leaf-spine ↔ 2D-full-mesh）、改变了 BER（1e-9 ↔ 1e-3）、改变了 FEC 码，正是误差最不共模的三种变化。

**我建议作者补的实验**：对每个 Case Study 的结论，用 `Φ` 因子的 ±1σ 区间（或直接对 H200/C500 两个平台的 MAPE 取包络）做一次 Monte-Carlo，报"TPOT 变化 = −2.95% [−8.2%, +1.9%]"这种形式。以本文的代理模型结构，这个实验半天就能跑完——因为它就是 20.5 µs × N。

### 5.4 四个"平台"里只有两个是硬件验证

| 平台 | 论文措辞 | 实际参考 | 配置数 | 消息范围 | 可信度 |
|------|---------|---------|-------:|---------|--------|
| H200 | "real hardware profiling" | 自测 8-GPU | **21** | 1 KB\~1 GB | ✅ 硬件 |
| C500 | "real hardware profiling" | 自测 4/8-GPU | **8** | 1 KB\~2 GB | ✅ 硬件 |
| NVL72 | "open-source data [37]" | **CoreWeave 公开 nccl-tests** | **1** | 512 MB\~8 GB | ⚠️ 第三方、单配置、只测大消息 |
| UB | "official ns-3-UB simulator supplies the UB results" | **另一个模拟器** | **4** | 1 KB\~1 GB | ⚠️ **模拟器对模拟器** |

**1.76% 这个"最好看的数字"来自 1 个配置、1 个集合操作（AllReduce）、1 个消息区间（512 MB\~8 GB，全是大消息）**。大消息是 Lat-BW 模型都能做到 20% 以内的区间，也正是协议机制最不重要的区间。把它和 H200 的"21 配置 × 1 KB\~1 GB"并排成"ProtoBridge 平均误差 17.8%/10.3%/1.76%/2.77%"，读者会误以为四个平台的验证强度相当。**实际上 1.76% 不是精度证据，是"没被证伪"的证据。**

UB 的 2.77% 同理：它是"ProtoBridge 与 ns-3-UB 的一致度"，不是"与华为硬件的误差"。作者在正文写得很清楚，但在图 9 的并列里消失了。而 **UB AllToAll 的 8.65%** 才是那一组里唯一有意义的数字（另一侧 68.59%\~75.35% 的三个 backend 都被证伪了）。

### 5.5 设计空间数字的因子化核验

论文给了三个设计空间数字。我逐个做了因子分解：

| 论文数字 | 我的分解 | 是否闭合 |
|---------|---------|:--------:|
| CPO: **38,232** 个设计点 | 531 互连设计 × **72** 错误处理配置；72 = 4（FEC：关闭 + 3 个 RS 码）× 2（GBN/SACK）× 9（重传缓冲 0\~8 MB） | ✅ 精确闭合 |
| CPO: **531** = 39 O/E + **492** CPO | 492 应为 9（3 通道数 × 3 速率）的整数倍，但 492/9 = 54.67 **不整除** | ⚠️ **不闭合** |
| 内存池: **151** 个设计点 | 23 个 no-pool 配置 + 64 个 pool 结构 × 2 个基础 fabric = 23 + 128 = **151** | ✅ 精确闭合 |

> ⚠️ 492 不能被 9 整除，说明 CPO 设计空间里**每个通道数对应的拓扑数量不同**（论文只说了 32ch 用 leaf-spine、64/128ch 用 2D-full-mesh），而这个多重度论文没有交代。这不是错误，但意味着"492 个 CPO 设计"这个数字无法被读者独立重建——而它正是 38,232 的分母之一。

### 5.6 "一小时扫 38,232 个设计点"与论文自己的操作数不相容

用论文自己给的两个数推一遍：

- 代理单算子：**20.5 µs**
- 一次端到端 serving 配置的算子数：**7,869 \~ 24,252**

则单个设计点的代理求值成本 = `7,869 × 20.5 µs = 0.161 s` 到 `24,252 × 20.5 µs = 0.497 s`。

扫 38,232 个设计点需要 **6,167 s \~ 19,010 s = 1.7 \~ 5.3 小时**。

论文说的是"one hour"。**差了 1.7\~5.3 倍。**

再看论文自己的另一个数据点：Case Study I 的 151 个设计点用了 **58 分钟**（51 分钟代理 + 7 分钟包级精算），即 **每个设计点 20.3 秒**——比 0.161\~0.497 s 高出 40\~125 倍，因为那 151 个"设计点"内部还要枚举 2,353 种合法并行组合 × batch 1\~512。

> ⚠️ **结论不是"论文在吹"，而是"缺一张运行时间表"**。三个可能的解释都成立：(a) CPO 案例每个设计点只评估论文 Fig. 17 的 27 个算子（→ 38,232 × 27 × 20.5 µs ≈ 21 秒，比一小时少 170 倍）；(b) 只算了代理、没算前 15% 的包级精算；(c) 用了更小的 batch/并行网格。**论文必须说明 per-design 的算子数与是否含精算阶段，否则"one hour"不可复现。** 按 15% 阈值外推，若 CPO 案例也做包级精算，38,232 × 15% = 5,735 个设计点 × 18 s（Case Study I 实测的每点精算成本）≈ **29 小时**——这与"一小时"完全不是一个量级。

### 5.7 EP AllToAll 的 1.401× 与消息大小完全无关 → 不是"拥塞"

论文 6.2 节的 insight 写道："for decode AlltoAll, increasing channel number provides a **39% improvement**. This is because increasing channel number gives us a larger topology design space... **the network contention is greatly reduced** for AlltoAll communications."

我从 AE 的 `cpo/operations/operation_summary.csv`（270 行 = 3 模型 × 9 算子 × 10 设计）里取 128ch × 800 Gb/s 的数据：

| 模型 | 算子 | 消息大小 | O/E 延迟 | CPO 延迟 | speedup |
|------|------|---------:|---------:|---------:|--------:|
| GLM-5.2 | decode_ep_dispatch | 24,576 B | 21.14 µs | 15.09 µs | **1.401** |
| DeepSeek-V3 | decode_ep_dispatch | 28,672 B | 21.14 µs | 15.09 µs | **1.401** |
| Qwen3-235B | decode_ep_dispatch | **512 B** | 20.12 µs | 15.09 µs | **1.401** |

> 🔍 **三个完全不同的消息大小（512 B / 24 KB / 28 KB）给出完全相同的 1.401×**。如果是"拥塞减少"，512 B 的消息根本不可能产生拥塞，增益必然趋近 1.0×。**所以这 39%/40% 的增益不是拥塞效应，而是一个固定的 per-hop/startup 差**：O/E（leaf-spine，1,024 GPU 下 3 跳）约 20.1 µs，CPO（2D-full-mesh，2 跳）约 15.1 µs，差 5.0 µs。
>
> 顺带看整个 decode 侧的形状：所有 ≤512 B 的算子都落在 **15.01 µs**，4 KB 是 15.31 µs，12 KB 是 15.36 µs，917 KB 才到 21.30 µs。**decode 侧几乎全是启动延迟，模型对消息大小在亚毫秒区间基本不敏感。** 这也解释了为什么 decode 的"0.99\~1.40×"是一组离散的台阶值而不是连续曲线。

**这条的意义**：论文的机制归因（contention）与数据不符，正确的表述应该是"通道数增加使 2D-full-mesh 可行，把 1,024 GPU 的跳数从 3 降到 2，省下约 5 µs 固定启动延迟"——这既更准确，也更有设计指导性（因为它说明**在 decode 侧要优化的是跳数和 startup，不是带宽**）。

### 5.8 CPO 的 −12.4% 在 18 个设计点上是常数 → 是模型项，不是设计结论

论文 6.2 节的核心负面结论："At BER 10⁻³, the best 128×800-Gb/s design ... **reduces Qwen3-235B TGS by 12.30%**... a high BER of 10⁻³ nearly destroys all improvements that CPO brings."

我把 AE `published/fig18.csv` 里 Qwen3 在 BER=10⁻³ 的 18 个格子全列出来：

| 通道数 \ SerDes | 200 Gb/s | 400 Gb/s | 800 Gb/s |
|------|---------:|---------:|---------:|
| 128 | −12.4% | −12.3% | −12.3% |
| 64 | −12.6% | −12.4% | −12.3% |
| 32 | −12.9% | −12.6% | −12.4% |

> 🔍 **全部 18 个格子在 −12.3% \~ −12.9% 之间，跨度只有 0.6 个百分点**，而这条轴上的设计差异是：每 GPU 互连带宽 32×200 Gb/s = 6.4 Tb/s 到 128×800 Gb/s = **102.4 Tb/s，相差 16 倍**；拓扑从 leaf-spine 到 2D-full-mesh。
>
> **一个在 16 倍带宽差与两种拓扑上都完全不变化的 12% 损失，不可能来自链路设计。** 它只可能来自某个对所有设计点统一施加的模型项。论文自己 Eq.(5) 里的 FEC 线膨胀就是唯一符合这个形状的项：
>
> - RS(576, 514, 31)：`N/K − 1 = 576/514 − 1 = **12.06%**`
> - RS(544, 514, 15)：5.84%
> - RS(528, 514, 7)：2.72%
>
> 观测值 −12.3% \~ −12.9% 与 12.06% 的差只有 0.3\~0.8 个百分点，多出来的部分可以归给重传。**换句话说：Qwen3 的"CPO 让 TGS 掉 12%"很可能就是"为了在 10⁻³ BER 下活下来必须用最强 FEC，而最强 FEC 要多吃 12% 的带宽"**——这对 512 B 的专家 AllToAll 是致命的（因为它的时间几乎全是 startup，带宽翻倍也救不了，只能白白多吃 12%），对 1.5 GB 的 prefill bulk 则完全可忽略（那是它拿到 13× 加速的原因）。
>
> ⚠️ 我无法确认这个机制：AE 明确写了"final Figure 18 per-cell design selections are **unavailable**"。所以我把它标为**推断**。但无论机制如何，**"16 倍带宽差不变"这个事实本身就已经否定了"链路设计决定这 12%"的叙事**，而正确的 insight 应该是：**在 patchy BER 下，纠错码的线膨胀是一个与规模无关的固定税，它杀死的是小消息，不是大消息。**

### 5.9 通道数与拓扑完全混淆 → 39% 的归因不成立

论文的 insight 2："use the optical I/O budget to increase **connectivity** before increasing per-channel rate... additional channels can change the **feasible topology** and remove shared-path contention."

而 Setup 里有一句致命的自我暴露："**64- and 128-channel designs use 2D-full-mesh topology, compared to leaf-spine topology in the 32-channel design**."

**在这个设计空间里，"通道数"与"拓扑类"是完全共线的**：32ch ⟺ leaf-spine，64/128ch ⟺ 2D-full-mesh。因此"增加通道数带来 39% 提升"与"从 leaf-spine 换到 2D-full-mesh 带来 39% 提升"**在统计上不可区分**。

论文的 insight 措辞（"prioritize channel count **and** topology construction"）把两件事并列，实际上掩盖了问题：**如果要证明"通道数本身"有用，必须构造一个 32 通道的 2D-full-mesh**（带宽与 32ch 相同、拓扑与 128ch 相同）；要证明"拓扑本身"有用，必须构造一个 128 通道的 leaf-spine。论文一个都没做。

我的判断（基于 5.7 的数据）：**真正的变量是跳数/拓扑**，通道数只是"能不能用 2D-full-mesh"的使能条件。这个结论与论文的 insight 在工程建议上一致，但因果链不同——而因果链决定了下一步该优化什么。

### 5.10 128×800 Gb/s = 102.4 Tb/s/GPU，但论文不建功耗

Case Study II 的最优点：**128 通道 × 800 Gb/s = 102,400 Gb/s = 102.4 Tb/s = 12.8 TB/s 每 GPU**。

横向量一下：

| 参照 | 每 GPU/加速器互连带宽 |
|------|---------------------:|
| 本文 O/E 基线（18 × 400 Gb/s） | 7.2 Tb/s（0.9 TB/s） |
| NVL72（18 plane × 400 Gb/s） | 7.2 Tb/s（0.9 TB/s） |
| H200 HBM 带宽 | 4.8 TB/s |
| **本文 CPO 最优点** | **102.4 Tb/s（12.8 TB/s）** |

**这是 NVL72 的 14 倍、超过 HBM 带宽的 2.7 倍。** 按论文引用的"CPO 比电链路低 30% 功耗/bit"，即便乐观取其 3 pJ/bit，仅这 102.4 Tb/s 的 I/O 就是 **307 W**——相当于一整块 GPU 的功耗预算，还没算 128 个激光器/引擎的温控。

而**全文从头到尾没有建模功耗或成本**（我检索过：power/energy 只出现在"CPO 卖点是低功耗"这一句动机里，以及引用的文献里）。CPO 存在的**首要理由**就是能效与带宽密度，而本文用它做设计空间探索却把能效这一维整个丢掉了。这不是"没做"，而是"结论的方向被这一维决定"：如果 12.8 TB/s/GPU 的功耗预算是 300 W+，那它根本不是一个可部署的设计点，而 prefill 的 25× 加速也就没有意义（因为它买不起）。

**同理**：Case Study I 的 HBF 池带宽 3.2 TB/s/node。我拿 Fig. 16 的公开曲线（`published/fig16-curve.csv`）做了敏感性分析，见 5.11——结论是 400 GB/s/node 就够了，**3.2 TB/s 是 8 倍过设计**。两个 Case Study 都有一个"我给了一个极其充裕的资源，然后发现这资源很有用"的结构。

### 5.11 我重读 Fig. 16 得到的更锐利结论：带宽门槛 400 GB/s、延迟容忍 5 ms

论文对 Fig. 16 只写了一句"TGS and interactivity are less sensitive to the latency near G1"。我把 AE 公开的 34 行曲线数据整理成表：

| 扫描 | 取值 | 归一化 TGS | 归一化 interactivity |
|------|-----:|-----------:|---------------------:|
| **带宽**（GB/s/node） | 50 | 0.415 | 0.277 |
| | 100 | 0.637 | 0.488 |
| | 200 | 0.841 | 0.742 |
| | **400** | **0.999** | **0.999** |
| | 800 / 1600 / 3200 / 6400 | 1.000 | 1.000 |
| **延迟**（µs） | 1 / 5 / 20 / 100 / 500 / 1000 / **5000** | **1.000** | **1.000** |
| | 10,000 | 0.911 | 0.848 |
| | 20,000 | 0.769 | 0.643 |

> 🔍 **这是全文最干净的一张"设计规则"，而论文把它当敏感性附录一笔带过**：
>
> 1. **带宽门槛是 400 GB/s/node**（此时已 99.9% 饱和）。对照 Table IV：HBF 3.2 TB/s 是门槛的 **8 倍**；LPDDR5X 335 GB/s 已接近门槛（约 0.96）；NVMe 14 GB/s 只有门槛的 **3.5%**（TGS 约 0.2）。**所以"内存池的所有 Pareto 点都用 HBF"这个结果的真正原因是容量/带宽比，而不是 HBF 的带宽有多高**——HBF 的 3.2 TB/s 有 8 倍是浪费的，它赢在 1.024 TB/node 的容量。
> 2. **延迟容忍到 5,000 µs（等于 250 倍的 HBF 实际延迟 20 µs）才完全无损**，10 ms 才掉 9%。这意味着**"远程内存池的延迟"在这个 workload 下根本不是约束**——5 ms 的容忍度足够跨机架、跨交换机层、甚至跑一趟 NVMe 队列。论文的 insight"can tolerate additional fixed latency"是对的，但**它低估了自己结论的强度：不是"能容忍一点延迟"，而是"延迟这一维可以整个不用考虑"**。
>
> 合并起来，Case Study I 的正确设计规则应该是：**先按容量选介质，再验证它 ≥400 GB/s/node；延迟项可以忽略。** 这条规则的工程价值高于论文原文的"HBF 胜出"。

### 5.12 作者自己声明不可复现的两张图

AE 的 `REPORT.md` 最后一行："**The Figure 15 event trace and final Figure 18 per-cell design selections are unavailable.**"

- **Fig. 15** 是 Case Study I 的机制解释唯一载体——"GLM-5.2 让 4 层共享同一组稀疏 KV 索引，所以池读可以被另一 batch 的 4 层执行隐藏"。这个"四个 layer 共享索引"的结论**只存在于那张 timeline 图里**，数据不可得。
- **Fig. 18 的逐格设计选择**不可得，直接导致 5.8 里那个 −12.4% 无法定因。

> 🔍 在 HPCA 的 artifact 里，主动声明"这两张图不可复现"是诚实的，值得肯定；但从读者角度，**Case Study I 最核心的因果机制和 Case Study II 最关键负面结论的定因，都落在不可复现的那一侧**。这不是造假，是"结论的强度超过了证据的可得性"。

### 5.13 代码 >> 论文：仓库里已经有论文声称"future work"的东西

论文 7 节最后："Extending ProtoBridge to scale-out protocols such as **RDMA and TCP** requires additional engineering effort and **remains future work**."

但我核对了公开仓库的目录树（`src/gpu-cluster`，148 个文件 / 约 2.5 MB 源码）：

| 仓库里已有的东西 | 论文里的对应 |
|-----------------|-------------|
| `roce-protocol-model.cc`、`roce-payload-builder.cc`、`p2p-roce*.cfg`、`rdma-*.cfg`（18 个协议配置） | 声称是 future work |
| `ibgda-p2p.cfg`、`ibgda-roce.profile` | 未提 |
| `hccs-protocol-model.cc`（华为 HCCS）、`ici-protocol-model.cc`（TPU ICI）、`if-protocol-model.cc`（Gaudi IF）、`mccl-protocol-model.cc`（MetaX MCCL） | 只提了 MCCL/C500 |
| `cuda_emulator/`（LD_PRELOAD 拦截 cuda/cublas/nccl + Mooncake KV patch） | 未提 |
| `trace_tools/`（SGLang / nsys trace 采集与转 ns-3 trace） | 未提（正文只说复用 ASTRA-sim 的系统模型） |
| `configs/hardware/`：`ascend-910b`、`ascend-ub-superpod`、`huawei-ub`、`tpu-v4`、`gaudi3`、`mi300x`、`a800`、`h100` 等 11 个平台 profile | 论文只验证了 4 个 |

> 🔍 **两种解读，都对作者不利**：
> (a) 这些东西**能跑但没验证**，所以被论文排除——那读者拿到的"支持 4 个协议族"其实是"支持 4 个已验证 + 12 个未验证"；
> (b) 这些东西**是新加的、论文投稿后才放进主仓**（主仓最后 commit 2026-11-**11**，AE 仓 2026-11-27，论文 11-23）——那就是版本漂移。
>
> 无论哪种，**"论文 = 代码"这个等式在本文不成立**，而 artifact evaluation 的常规做法是 pin 一个 commit 并在 README 里说明差异。这一点论文和 AE 都没做。

---

## 六、两个 Case Study

### 6.1 Case Study I：scale-up 内存池

**动机**：百万级上下文的 KV cache 超过全集群 HBM 总和，把内存池挂在 scale-up fabric 上是最自然的扩展，但池访问与 LLM 通信共享同一条 fabric。

**设置**

| 项 | 值 |
|----|----|
| 计算 | 128 × H200（141 GB/GPU，合计 18 TB HBM） |
| 模型 | DeepSeek-V3、GLM-5.2、Qwen3-235B |
| 请求 | 1 M context、8,192 input、1,024 output token |
| batch | 1 \~ 512（每 replica） |
| 并行 | 2,353 种合法并行组合（含 colocated 与 PD 分离，P/D 从 8/120 到 120/8，8 GPU 步长；replica 分配 16/32/64） |
| EP | prefill 用 DeepEP normal mode，decode 用 low-latency mode |
| 无池拓扑 | **23 个配置**，10 个拓扑族（ring / hypercube / 2D mesh 直连；multiplane / NVL-style / leaf-spine / 3-level Clos / fat-tree / Dragonfly+ / rail-optimized fat-tree 交换） |
| 链路 | 每 GPU **18 条 × 200 Gb/s 双向**（= 450 GB/s 单向，对齐 NVLink4 per-direction） |
| 池结构 | 3 种介质（LPDDR5X / NVMe / HBF）× 1\~46 节点 × 池内数据（KV / 专家权重 / 两者）× 直挂或经 leaf 交换机 → **64 种**，施加在 2 个基础 fabric 上 |
| 设计点 | 23 + 64 × 2 = **151** |
| 运行 | **58 分钟**（51 min 代理 + 7 min 包级精算） |

**内存层级（Table IV，我整理成表）**

| 层级 | 容量 | 读带宽 | 固定延迟 | 相对 HBM 带宽 |
|------|------|-------:|---------:|-------------:|
| H200 HBM | 141 GB/GPU | 4.8 TB/s | 不计 | 1× |
| Host DRAM | 256 GB/GPU | 64 GB/s | 2 µs | 1/75 |
| Host SSD | 3.84 TB/GPU | 6.8 GB/s | 80 µs | 1/706 |
| **LPDDR5X 池** | **480 GB/node** | **335 GB/s** | **1 µs** | 1/14 |
| **NVMe 池** | **30.72 TB/node** | **14 GB/s** | **60 µs** | 1/343 |
| **HBF 池** | **1.024 TB/node** | **3.2 TB/s** | **20 µs** | 1/1.5 |

**结果**

- 内存池只把 **GLM-5.2** 的 TGS-interactivity 前沿推前，DeepSeek-V3 与 Qwen3-235B 基本没动。
- **所有池的 Pareto 点全部使用 HBF**。
- 代表点 **G1**：P/D = 128/128（不分离），8 个 replica × TP=16，**46 节点 HBF KV 池**挂在 rail-optimized fat-tree 上，interactivity 与 TGS **各提升 1.31×**（AE 复现：1.30574×）。
- 机制：GLM-5.2 的 78 层里有 **75 层是稀疏注意力**，1 M 上下文下每层只读被选中的 2,048 个 token + 索引摘要 = **稀疏层 KV 的 0.54%**。且**每 4 层共享同一组稀疏索引**，所以池读可以被另一 batch 的 4 层计算遮住（Fig. 15a）。而 dense 注意力（Fig. 15b）每层都要读 KV，GPU 只能等池 → 没有收益。

> 🔍 **我的增量**：把 Fig. 16 的曲线（5.11）叠加到这张表上，可以给出比论文更硬的设计规则：**HBF 的 3.2 TB/s 是门槛（400 GB/s）的 8 倍，延迟 20 µs 只有容忍上限（5,000 µs）的 0.4%。真正起作用的是 1.024 TB/node 的容量，以及 ≥400 GB/s 的带宽门槛。** 换句话说：**如果有一种介质给出 500 GB/s/node + 极大容量 + 10 ms 延迟，它同样能拿到 1.31×，而且更便宜。** 论文的"HBF 胜出"是正确的观察，但结论应该是"介质选择由容量/带宽比决定，延迟项可以删掉"。

> ⚠️ **另一个我在意但论文没讨论的点**：G1 的 46 节点 × 1.024 TB = **47 TB 池**，而 128 GPU 的 HBM 总共 18 TB。**池是集群 HBM 的 2.6 倍。** 那么这 1.31× 里有多少来自"容量解锁了 8 replica × batch 64"、有多少来自"池比 host DRAM/SSD 快"？论文的表述是后者（"providing much faster memory accesses than host DRAM and SSDs"），但从 Fig. 14 的前沿形状看，主因几乎肯定是前者。这需要一次"等容量、换介质"的实验来分离（同样的 47 TB，用 LPDDR5X 需要 ~98 节点——而 LPDDR5X 带宽 335 GB/s 刚好在门槛上，正好能测出"容量 vs 带宽"的分离）。**这个实验没做，而它是本文两个 Case Study 里最容易补的一个。**

### 6.2 Case Study II：CPO 全光互连

**动机**：千卡以上的超节点需要更高带宽密度与更长 reach；CPO 把光引擎贴近 GPU/交换机，缩短电通道。论文引用业界数据：32 通道 × 200 Gb/s，带宽密度 2×，每 bit 功耗低 30%。

**设置**

| 项 | 值 |
|----|----|
| 计算 | **1,024 × GB200**（186 GB HBM，8 TB/s，2.5 PFLOPS dense BF16） |
| 请求 | 1 M token，batch 1\~1024 |
| O/E 基线（按距离选介质） | ≤2 m 无源铜缆、2\~5 m 有源电缆（ACC）、>5 m 光纤；**18 通道 × 400 Gb/s**，39 种拓扑 |
| CPO | **32 / 64 / 128 通道 × 200 / 400 / 800 Gb/s**；每次光电转换 +10 ns；**492 种**互连设计 |
| 合计 | 531 互连 × 72 错误处理配置 = **38,232 设计点** |
| BER | 10⁻⁹ \~ 10⁻³（6 档） |
| FEC | 关闭 / RS(528,514,7) / RS(544,514,15) / RS(576,514,31) |
| 重传 | GBN 或 SACK，缓冲 0\~8 MB |
| 拓扑 | 32ch → leaf-spine；64/128ch → 2D-full-mesh（并加入 routed 2D-full-mesh Clos） |

**逐算子结果（🔍 我从 AE `cpo/operations/operation_summary.csv` 重算，128ch × 800 Gb/s，BER 10⁻⁹）**

| 模型 | 算子 | 大小 | O/E | CPO | speedup |
|------|------|-----:|----:|----:|--------:|
| GLM-5.2 | prefill_bulk | 1.61 GB | 3,593 µs | 145 µs | **24.81×** |
| GLM-5.2 | prefill_pcp_output | 805 MB | 1,691 µs | 368 µs | 4.60× |
| GLM-5.2 | prefill_pcp_kv | 75.5 MB | 172 µs | 48.5 µs | 3.56× |
| GLM-5.2 | decode_allreduce | 786 KB | 20.55 µs | 15.61 µs | 1.32× |
| GLM-5.2 | decode_ep | 24 KB | 21.14 µs | 15.09 µs | 1.40× |
| GLM-5.2 | decode_dcp_* | 4\~196 KB | 15.3\~15.7 µs | 15.4\~15.5 µs | **0.995\~1.016** |
| DeepSeek-V3 | prefill_bulk | 1.88 GB | 4,189 µs | 164 µs | **25.50×** |
| Qwen3-235B | prefill_bulk | 1.07 GB | 2,400 µs | 183 µs | 13.12× |
| Qwen3-235B | decode_ep | **512 B** | 20.12 µs | 21.66 µs | **0.929** |
| Qwen3-235B | decode_allreduce | 16 KB | 16.35 µs | 16.59 µs | 0.986 |

> 🔍 **这张表把论文的叙事说清楚了，也说穿了**：prefill 的 3.56\~25.5× 就是"带宽换成 14 倍，带宽受限的操作就快 14 倍"（再叠加固定 startup 的 Amdahl 效应，所以 24.8× 略高于 14×）。这**不是洞察，是算术**。真正的洞察在 decode 侧那一片 **0.93\~1.40×** 的格子里——那里的结论是"decode 不吃带宽，吃的是 startup 与跳数"。而论文把前者当成主结果（"CPO 让 prefill 快 3.55\~24.8×"），把后者埋在括号里。

**Table V（🔍 我补了百分比变化列，论文只给绝对数）**

| 模型 | 指标 | O/E | CPO（128×800G） | 我算的变化 |
|------|------|----:|----:|--------:|
| DeepSeek-V3 | TTFT | 63.49 s | 63.22 s | **−0.43%** |
| DeepSeek-V3 | TPOT | 24.75 ms | 24.02 ms | **−2.95%** |
| GLM-5.2 | TTFT | 3.834 s | 3.543 s | **−7.59%** |
| GLM-5.2 | TPOT | 9.252 ms | 8.386 ms | **−9.36%** |
| Qwen3-235B | TTFT | 39.10 s | 38.85 s | **−0.64%** |
| Qwen3-235B | TPOT | 12.79 ms | 13.11 ms | **+2.50%** |

**论文的两条 insight**

1. **操作大小决定 CPO 带宽是否有用**：大的 prefill 操作能摊薄协议启动与光电转换延迟，所以随每 GPU 带宽线性受益；多数 decode 操作太小，摊不动。
2. **先用光 I/O 预算买连通性，再买单通道速率**：千卡规模下增加通道数能改变可行拓扑、消除共享路径争用，而同通道数提高速率只是保留原有瓶颈。

> 🔍 **对 insight 2 的反驳见 5.9**（通道数与拓扑完全共线，归因不成立）。
> 🔍 **对 insight 1 的补充见 5.8**（Qwen3 的 −12.4% 是 16 倍带宽不变的常数 → FEC 线膨胀，不是链路设计）。
> ⚠️ **两处论文没算但决定结论的账**：(a) 功耗/成本完全未建模（5.10）；(b) TPOT 变化幅度低于论文自己的噪声带（5.3）。

---

## 七、亮点与局限

### 7.1 亮点

1. **OTP/PEX 分层是真正的抽象贡献，不是包装。** 判据很硬：SUE 用 **50 行配置**复现，而 SUE-Sim 为同一协议加 **≈9k 行 ns-3 代码**（我核对了那个配置文件确实是 50 行）。这类"实现代价降 180 倍"的抽象在系统论文里极少能量化。
2. **Table I 的定位方式诚实。** 不声称精度最高，只声称覆盖面最全，并明确标出 ASTRA-sim 在哪些格子里是 △。
3. **UB AllToAll 那一组数字（8.65% vs 68.59/56.96/75.35%）是全文最有说服力的实验。** 尤其是 ns-3 backend 比 analytical backend 更差（75% vs 69%）——细粒度仿真 + 错误机制 = 双重失败，这个反直觉结果值得单独引用。
4. **代理模型是白盒的**，每个因子可追溯到机制；因此它在"留出一整个算法/GPU 数/误码区间"的泛化测试里不掉精度，而 RF/XGB/MLP 显著掉。这是"物理结构 > 拟合能力"的一个干净例证。
   > ⚠️ **但要精确**（见 9.4）：白盒化只成立于 **Φ 的形状**这一层；tree 与 full-mesh 的**绝对水平是对 ns-3 扫点的 back-fit**（主仓 `doc/CALIBRATION.md` 自认 "A surrogate fit to packet simulation"，tree 两个拟合参数、MAPE 1.88%；fullmesh 一个拟合参数、MAPE 0.10%）。AE 的 `WHITEBOX_SURROGATE.md` 写的 "zero fitted constants" 与主仓文档及代码直接矛盾，不可引用。
5. **可复现性是同类论文的前 5%。** 两个公开仓库 + SHA256 清单 + 逐图脚本 + 每次运行的 provenance JSON + 一张"论文数值 vs 复现值 vs 是否吻合"的对照表（25 行里 24 行 True）。**绝大多数 HPCA 论文没有这个。**
   > ⚠️ 但两个仓**已分叉**（9.1）：主仓缺 `artifacts/`、`sue-200g.profile`、11 个 hardware profile；AE 缺 RDMA/PCIe 全栈、`surrogate/` 单测、`doc/CALIBRATION.md`。**"双仓"不等于"可一键复现"，需要按实验分别 pin 不同的仓。**
6. **两个 Case Study 选的题目是对的**（内存池 + CPO 都是 2026 年真正在争论的方向），且都给出了可反驳的具体数字而不是趋势图。

### 7.2 局限（编号 + 证据来源）

1. **两个 Case Study 的主要结论幅度落在论文自己的噪声带内。** 证据：论文自报"10% 时序噪声 → TTFT/TPOT 变化 5.3%"，而 Table V 的 TPOT 变化是 −2.95% / +2.50%（两个模型）。见 5.3。
2. **"1.76% 精度"来自 1 个配置、1 个集合操作、只测 512 MB\~8 GB。** 证据：AE `platforms/nvl72/summary.csv` 只有一行 `coreweave-allreduce`。见 5.4。
3. **"UB 2.77%"是模拟器对模拟器的一致度，不是与硬件的误差。** 证据：论文 Table III 与 AE `RISKS.md`（"The UB reference uses the independently configured ns-3-UB simulator"）。见 5.4。
4. **MLP 基线在正文里被写成 28.3%，实际是 18.29%。** 证据：AE `results.csv` 唯一一行 `matches_printed_precision = False`。见 5.1。
5. **摘要的 55.7% → 11.8% 无法溯源，且两个数不同口径。** 证据：11.8% = 34 配置中位数（11.8146）；55.7% 在全部公开产物中不存在。见 5.2。
6. **CPO 设计空间里通道数与拓扑完全共线，39% 增益的归因不成立。** 证据：论文 Setup 自述 32ch 用 leaf-spine、64/128ch 用 2D-full-mesh；且 3 个不同消息大小给出完全相同的 1.401×。见 5.7、5.9。
7. **功耗与成本完全未建模，而 CPO 的首要理由是能效。** 证据：全文检索 power/energy 只出现在动机句与引用里；最优点 102.4 Tb/s/GPU = NVL72 的 14 倍。见 5.10。
8. **两张关键图作者自己声明不可复现。** 证据：AE `REPORT.md` 末行（Fig. 15 事件 trace、Fig. 18 逐格设计选择）。见 5.12。
9. **"一小时扫 38,232 设计点"与论文自己的算子数不相容（1.7\~5.3 h），且未说明是否含包级精算。** 见 5.6。
10. **公开仓库的实现范围远大于论文验证的范围，且论文声称的 future work 已经在仓库里。** 证据：`src/gpu-cluster` 已有 RoCE/RDMA/IBGDA/HCCS/ICI/IF/CUDA-emulator/SGLang-trace；论文 7 节说 RDMA/TCP 是 future work。见 5.13。
    > ⚠️ **需按仓区分**（9.1）：RoCE/RDMA/IBGDA/PCIe 与 CUDA-emulator/trace_tools **只在主仓**；HCCS/ICI/IF 与 11 个 hardware profile **只在 AE**。主仓 commit 早于论文 12 天，所以这些不是"投稿后偷偷加进来的"。
11. **规模覆盖：验证在 4\~72 卡，结论下到 1,024 卡。** C500 是 4/8 卡；H200 是 8 卡；NVL72 72 卡；只有 UB 达到 64。而 Case Study II 用 1,024 GPU。**没有任何一个 1,024 卡规模的硬件验证**，跨规模外推只有"拓扑结构相似"这一条论证。
12. **训练场景未覆盖。** 论文在 7 节承认需要 workload-specific OTP schedule。而 Chakra/ASTRA-sim 的生态里，训练才是 scale-up fabric 的主战场（一个 DP/TP/EP 组合的集合通信模式与 serving 完全不同）。
13. 🔍 **"13.4% 代理精度"是一个跨 schedule 的均值，掩盖了 6 倍的结构差异（新增，见 9.5）。** 主仓自测：ring 1.87% / fullmesh 0.12% / tree 11.13% / nvls 11.82%。更关键的是 **nvls 的比值区间是 1.070\~1.167，全部 > 1——单向高估**。这直接否掉了 5.3 里"误差可能共模抵消"那个最有利的辩护：一个带确定符号的偏置，在两个设计点之间相减时不会消失。
14. 🔍 **"20.5 µs/算子"只对 ring/BER=0 成立，BER 路径实测慢 10\~75 倍（新增，见 9.6）。** 实测：ring BER=0 为 3.11 µs，tree+BER 1e-3+FEC+LLR 为 304 µs。代理的实现按 fragment 数线性循环（`_bulk_fragment_count`，291 次/predict），不是纯闭式 O(1)。因此"20.5 µs"与"一小时扫 38,232 点"**不能同时成立**——按 BER 路径估算需要约 12 小时。
15. 🔍 **两仓已分叉、且 AE 的文档夸大（新增，见 9.1 / 9.4）。** `sue-200g.profile` 只在 AE；"zero fitted constants" 只写在 AE 的 `WHITEBOX_SURROGATE.md`，与主仓 `CALIBRATION.md` 和代码双向矛盾；论文 Eq.(4) 在 AE 的 Fig-12 模型里是两个从未被调用的死函数。**"论文 = 主仓"与"论文 = AE"两个等式都不成立。**

---

## 八、个人评价

### 8.1 定位表（与 vault 内 9 篇最相关的笔记逐行对比）

| 维度 | **ProtoBridge** | [[Knowledge/论文分析/推理系统/Vidur 深度技术分析\|Vidur]] | [[Knowledge/论文分析/推理系统/LLMServingSim 2.0 技术分析\|LLMServingSim 2.0]] | [[Knowledge/论文分析/推理系统/Frontier 技术分析\|Frontier]] | [[Knowledge/论文分析/推理系统/Charon 统一训练推理仿真器 深度技术分析\|Charon]] | [[Knowledge/论文分析/推理系统/LLM-Emu 技术分析\|LLM-Emu]] | [[Knowledge/论文分析/推理系统/GenZ 深度技术分析\|GenZ]] | [[Knowledge/论文分析/芯片建模/BookSim 2.0 技术分析\|BookSim 2.0]] | [[Knowledge/论文分析/训练系统/Chakra 技术分析\|Chakra]] |
|---|---|---|---|---|---|---|---|---|---|
| 抽象层次 | **包级（协议→包→事件）** | 请求级 | 算子级 + 硬件 | 算子级 | 算子级 | 实机回放 | 解析式 | 包级（NoC） | 图级（算子+依赖） |
| 通信建模 | **协议驱动包交换 + 完成语义** | Lat-BW | Lat-BW + 硬件 | 算子延时 | 解析 + profiling | 真实通信 | 聚合 Lat-BW | 周期精确 NoC | 交给后端 |
| 协议可比性 | **✅ 同基底多协议，改配置** | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | △ |
| 精度（自报） | 13.8%（34 配置均值） | <9% | **0.95%** | — | <5.35% | <5% | 5.82% | 架构级 | — |
| 单次评估成本 | **2.38\~75.7 s（包级）/ 20.5 µs（代理）** | 秒级 | 分钟级 | 秒级 | 分钟级 | 实机时间 | 毫秒级 | 秒\~分钟 | — |
| 规模上限 | **1,024 GPU（案例）/ 128（验证）** | 单节点\~多节点 | 单节点 | 单节点 | 万卡训练 | 单节点 | — | 单芯片 NoC | 万卡训练 |
| 设计空间探索 | **✅ 38,232 点 / 1 h（代理）** | ❌ | ❌ | ❌ | △ 配置搜索 | ❌ | ❌ | ❌ | ❌ |
| 开源 | **✅ 双仓 + artifact** | ✅ | ✅ | ✅ | ❌ | ✅ | ✅ | ✅ | ✅ |

**公式化定位**：

> **ProtoBridge = Chakra/ASTRA-sim 的系统层调度 + ns-3 的包级时序 + 一层协议无关的 OTP 配置面 + 一个把 PEX 机制写成闭式项的解析代理。**
>
> 它在任何一个单一维度都不是最好的：精度不如 LLMServingSim 2.0（0.95% vs 13.8%）、易用性不如 Vidur、开箱精度不如 Charon、包级细节不如 BookSim 2.0、生态不如 Chakra。**但它是唯一一个能"在同一套基底上把 NVLink / UB / MetaXLink / SUE 横向比出协议效应"的工具**——而"协议效应"恰好是 2026\~2027 年超节点路线之争（NVLink vs UB vs UALink vs SUE）里最缺量化手段的那一维。

### 8.2 什么时候该用它，什么时候别用

| 场景 | 建议 |
|------|------|
| 比较两种 scale-up 协议的包级行为（信用流控 vs 窗口流控、FEC 强度、重传策略） | ✅ **强烈推荐**。这是它唯一不可替代的能力，UB AllToAll 的 8.65% vs 75.35% 就是证据 |
| 千卡超节点的拓扑/链路技术初筛 | ✅ 用代理扫，但**只信"排名"，别信绝对延迟**（代理 MAPE 13.4%，排序 87.8%） |
| 需要 ±3% 以内的 TPOT/TPFT 结论 | ❌ 别用。包级精度 10\~31%，端到端 4.5\~7.9%，且误差随 regime 剧烈变化 |
| 需要 LLM serving 的调度/批处理/batching 策略 | ❌ 用 Vidur / LLMServingSim / Frontier，本文把系统层整个外包给 ASTRA-sim 了 |
| 单芯片/NoC 级微架构探索 | ❌ 用 BookSim 2.0 / gem5，本文是集群级离散事件 |
| 训练场景 | ❌ 未覆盖 |
| 功耗/成本约束下的互连选型 | ❌ **完全未建模**，而这是 CPO 的核心维度 |

### 8.3 评分

**⭐⭐⭐⭐（4/5）**，拆开看：

| 维度 | 分 | 理由 |
|------|:--:|------|
| **问题选择** | ⭐⭐⭐⭐⭐ | 超节点协议之争确实缺一个"横向可比"的仿真基底，这个 gap 是真的 |
| **抽象设计** | ⭐⭐⭐⭐⭐ | OTP/PEX 分层 + 50 行配置 vs 9k 行代码，是本文最硬的贡献 |
| **工程实现** | ⭐⭐⭐⭐⭐ | ns-3 集成、8 worker 并行、双仓 artifact、provenance 齐全 |
| **可复现性** | ⭐⭐⭐⭐⭐ | 同类论文前 5%。主动披露不可复现的图、主动标出 MLP 数值不符 |
| **实验严谨性** | ⭐⭐⭐ | 逐配置误差不报、两个 Case Study 的结论幅度低于噪声带、通道数与拓扑共线、功耗不建模 |
| **结论可信度** | ⭐⭐⭐ | 机制方向大概率对（decode 吃 startup 不吃带宽），但幅度与归因多处不可分辨 |

**一句话**：**这是一篇"方法论值得学、结论要打折"的论文。** 值得学的是 OTP/PEX 这个分解（它把一个"每换协议重写几千行"的问题变成了"改配置"），值得警惕的是它在**把自己造的工具的输出当成真值**——13.8% 的误差棒被用来支撑 2.5% 的结论。

### 8.4 如果我是审稿人，会要求的三个补充实验

1. **误差传导的 Monte-Carlo**：用 `Φ` 因子的不确定区间（或 H200/C500 两平台 MAPE 的包络）对 Table V 与 Fig. 18 每个结论给出置信区间。以本文的代理结构，这是 20.5 µs × N 的成本，**没有理由不做**。
2. **解耦通道数与拓扑**：构造 32ch × 2D-full-mesh（同带宽、换拓扑）与 128ch × leaf-spine（同拓扑、换带宽）两个对照组。这一个实验就能把 insight 2 从"相关性"升级为"因果"。
3. **等容量换介质**：固定 47 TB 池容量，用 LPDDR5X（~98 节点，335 GB/s，正好在 Fig. 16 的门槛上）重跑 G1。把"容量收益"与"带宽收益"分离——也是半天的工作量。

---

## 九、代码级核验：主仓 vs AE 仓

> 本节结论来自 2026-11-30 对两个仓库的完整克隆（`git clone --depth 1`，主仓 `e4b5a07`、AE 仓 `68c3d27`）、全仓 grep 与**本地实测**，不是从文档推断。凡标「实测」的数字都是我在本机跑出来的。

### 9.1 两个仓已经分叉，不是"主仓 + 论文快照"

| | ProtoBridge（主仓） | ProtoBridge-AE |
|---|---|---|
| 最后提交 | **2026-11-11** `e4b5a07` | 2026-11-27 `68c3d27` |
| 体积 | 165 MB | 883 MB（`configs/` 554 MB + `artifacts/` 28 MB） |
| `src/gpu-cluster` 的 `.cc`+`.h` | 146 | 141 |
| `src/gpu-cluster/model` 文件数 | 62 | 58 |

> ⚠️ **勘误**：上文 5.13 写的"主仓最后 push 2026-11-25"是错的，实际是 **2026-11-11**——比论文（11-23）早 12 天。这个日期直接决定 5.13 里 (a)/(b) 两种解读哪一个是主要成分：主仓早于论文，所以"(b) 投稿后才放进主仓"站不住，**主要是 (a) 能跑但没验证**。

两个仓的独有文件是**互补而非包含**关系：

| 只在主仓 | 只在 AE |
|---|---|
| `surrogate/`：`whitebox_surrogate_v2.py` **2,669 行** + `test/test_theory.py` **1,768 行** + `calibration/h200_ring4_ar_baseline.json` | `artifacts/`（全部论文中间结果） |
| `configs/calibration/`：`tree_calib.json`、`fullmesh_calib.json`、`tree_sweep.csv`、`fullmesh_sweep.csv`、`roce_p2p_calib.json` | `doc/paper/experiments/`（逐图复现脚本 exp1\~exp4） |
| `test/parity/`：**21 个真的调用 ns-3 二进制**的 surrogate/协议对齐测试 | `src/gpu-cluster/configs/`：**11 个 hardware profile**（h200 / nvl72 / h100 / a800 / c550 / mi300x / gaudi3 / tpu-v4 / ascend-910b / ascend-ub-superpod / huawei-ub）+ 34 个 reference baseline + trace 配置 |
| `webui/`（Web UI + catalog + i18n，约 56 万字节） | 华为协议栈 `hccs-` / `ici-` / `if-protocol-model` |
| RDMA/IBGDA/PCIe 全栈：`rdma-operation-*`、`fabric-endpoint-rdma` / `-ibgda`、`pcie-fabric`、`dcqcn-rate-machine`、`rttcc-rate-machine`、`ethernet-switch`、`arbiter`、`voq-entry`、`so-header` | `memory-service-model`、`memory-access-traffic`、`serving-metrics`（TTFT/TGS/TPOT）、`workload-injector`、`trace-workload-injector` |
| `doc/SURROGATE.md`（530 行）、`doc/CALIBRATION.md`（346 行）、`doc/ARCHITECTURE.md` 的 OTP/PEX 分层章节 | `sue-200g.profile`、`ualink-200g.profile` |

三条直接后果：

1. **论文的实验只能从 AE 跑**（`doc/paper/experiments/exp1~exp4` 全在 AE）。主仓没有任何 DSE / 38,232 点脚本，只有一个 62 行的 `configs/dse/topo_specs.csv` 拓扑规格表。
2. **`sue-200g.profile` 只在 AE 存在。** 我在主仓 `find -iname "*sue*"` 只命中 ns-3 自带的 `wifi-issue-211-test-suite.cc`（子串误匹配）。**本文（以及摘要）反复引用的"50 行配置实现 SUE"，在主仓里不存在。**
3. **主仓完全没有 `src/gpu-cluster/configs/` 这个目录**——11 个平台 profile、34 个 reference baseline、trace 配置全部是 AE 独有。所以 5.13 那张"仓库里有 11 个平台 profile 但论文只验证 4 个"的表，**只在 AE 成立**。

### 9.2 AE 的 `h200-ll128.profile` 相对主仓是退化的

| 字段 | 主仓（59 行） | AE（39 行） |
|---|---:|---:|
| `StartupDelayLL` | 15000 | 15000 |
| `StartupDelayLL128` | **25000** | **15000** |
| `StartupDelaySIMPLE` | **46000** | **15000** |

主仓实现了论文 4.2 节说的 15 / 25 / 46 µs 三档协议 startup（LL <8 KB、LL128 8 KB\~2 MB、SIMPLE >2 MB 自动选择）；**AE 把三档全压成 15 µs**。而 exp3 的代理评测里 `startup_us` 也统一取了 15 / 23 µs——**小消息区间的误差有一部分来自这里，论文没有交代**。

### 9.3 论文 Eq.(4) 在 AE 里是死代码，在主仓里是活的

主仓 `surrogate/theory/whitebox_surrogate_v2.py:365`：

```python
def _credit_pressure(self, D, N, algo, cr, collective=None):
    """Credit-controlled paths: Phi = max(1, BDP / cr)"""
    ...
    return max(1.0, bdp / cr)        # ← 论文 Eq.(4) 原文
```

AE 里产出 Fig. 12 的 `doc/paper/experiments/exp3_surrogate/scripts/unified_analytic_surrogate_v2.py`：

```python
def credit_phi(cr):     # line 192  ── 定义了
def window_phi(...):    # line 62   ── 定义了
# 全文件 grep：这两个函数从未被调用
```

AE 实际用的是**加性** stall 项：

```python
def pipelined_credit_stall_us(burst_chunks, cr, N, ...):
    in_flight = 2.0 * burst_chunks
    if cr <= 0 or in_flight <= cr: return 0.0
    return (in_flight - cr) * rtt_c / in_flight
```

> 🔍 **论文正文的公式与产出正文数字的代码不是同一份，而且对得上公式的那份在主仓、产出 13.43% 的那份在 AE。** 这是本节最影响复现难度的判断——复现者若照 Eq.(4) 去找 AE 的代码，会找到两个死函数。

### 9.4 主仓自己承认哪些是拟合的——AE 的 `WHITEBOX_SURROGATE.md` 反而夸大了

主仓 `doc/CALIBRATION.md` 的 reference map 逐行标注了锚定方式：

| 案例 | 参考 | 原文 |
|---|---|---|
| H200 ring | H200 参考值 + 提交的 ns-3 baseline | 局部工作负载 |
| **Tree** | **ns-3 扫描** | *"A surrogate **fit to packet simulation**, without an H200 tree hardware reference."* |
| **Full-mesh** | **ns-3 扫描** | *"A surrogate **fit to packet simulation**, without a hardware reference."* |
| NVLS | multicast 推导 | *"1.07\~1.17 times ns-3"* |

tree 的拟合细节（36 点，N∈{4,8,16,32} × 1\~256 MB，18×170 Gb/s spray fabric）：

| 拟合量 | 值 |
|---|---:|
| tree 带宽 | **308,300 B/µs**（拟合后取整） |
| 固定 switch service | **1.06 µs**（拟合后取整） |
| 全点 MAPE | **1.88%** |
| SIMPLE 区间 MAPE | 2.00% |
| 每 N（4/8/16/32） | 2.39 / 1.28 / 1.63 / 2.25% |

`make_h200_tree_theory()` 的 docstring 连拟合历史都写进去了：

> *"**TWO fitted parameters** ... the old fit (275400 B/us, 4.10 us, **MAPE 12.65%**) was absorbing the per-packet derate into BOTH constants. The new fit: MAPE 1.88% ... **ns-3 anchored — no H200 tree hardware ground truth exists in this repo.**"*

对比 AE 的 `doc/paper/experiments/WHITEBOX_SURROGATE.md` 第一段：

> *"Every parameter in the model is derived from physical first principles ... with **zero fitted constants**."*

> 🔍 **两份文档直接矛盾，而主仓的说法才是对的。** AE 那份还逐项声明 `C_tree = 2/N`（推导）、`cr_sat = BDP_tree`（推导）、`BDP = 65.8`（由 `β_batch = 28` 推出）；而 `whitebox_surrogate.py` 里 `tree_credit_C = 0.24`、`tree_credit_sat = 64`、`bdp = 65` **全是硬编码默认值**，`β_batch = 28` 在 ns-3 源码里找不到任何对应实现。N=16 时 2/N = 0.125 ≠ 0.24，tree 的 credit stall 项偏大约 **1.9 倍**。
>
> **引用规范**：要引用"ProtoBridge 是无拟合白盒模型"时，用主仓 `CALIBRATION.md` 的口径（ring 拟合硬件、tree/fullmesh 拟合 ns-3、nvls 推导），**别引 AE 的 `WHITEBOX_SURROGATE.md`**。

### 9.5 主仓自测的跨 schedule 一致性，正好解释论文的 13.4%

`examples/gpu-cluster/surrogate_ns3_consistency.json`（8 GPU，每 schedule 3\~4 点，脚本可重跑）：

| preset | 点数 | MAPE | 比值区间 | 锚定方式 |
|---|---:|---:|---|---|
| fullmesh | 3 | **0.12%** | 0.997\~1.000 | ns-3 back-fit |
| ring | 4 | **1.87%** | 0.959\~1.019 | 硬件 back-fit |
| tree | 4 | **11.13%** | 0.797\~1.109 | ns-3 back-fit |
| nvls | 3 | **11.82%** | **1.070\~1.167** | profile 推导 |

> 🔍 **论文的 13.4% 一点都不冤**：ring/fullmesh 是 1% 量级，tree/nvls 是 11% 量级，八个点混合起来恰好 13%。
>
> 🔍 **nvls 的比值区间全部 > 1（1.070\~1.167）——这是单向高估，不是随机误差。** 论文把它平均进一个 13.4% 的标量里，把"ring 1.9% / nvls 11.8%，差 6 倍"这个结构整个掩盖了。这同时是 5.3 里"共模误差可在相减时抵消"那个辩护最强的反驳：**nvls 的误差有确定符号，两个设计点之间的差值是偏置之差，不是偏置相消。**
>
> 🔍 **tree 在一致性报告里 11.13%，在 36 点拟合集里 1.88%——同一模型、同一参数，两个数字差 6 倍。** 因为后者是 **in-sample**，前者跨了不同的 fabric 配置（18 链路 spray）与消息区间（4 MB 单点 20.3%）。**in-sample 的 1.88% 不能当精度证据用**；主仓自己在 `CALIBRATION.md` 末尾也写了 *"keep fitting points separate from the points used to report error."*

精度分层的真实结构：

| 层 | 能拿到的精度 | 原因 |
|---|---|---|
| 有硬件锚点（ring） | 1.9% | 177,000 B/µs 反推自 H200 实测 |
| 有 ns-3 扫点可拟合（fullmesh） | 0.1% | 但只在拟合范围内（D/N ≥ 2 MiB 的 SIMPLE 区间） |
| 只有 profile 推导（nvls） | 11.8% | multicast 串行化没被结构覆盖 → **单向高估 7\~17%** |
| 含 cut-through 细节（tree） | 11.1% | 4 MB 单点 20.3% |

### 9.6 🔍 实测："20.5 µs"只对最便宜的路径成立

主仓**没有任何 benchmark 脚本**（全仓 grep `perf_counter` / `timeit` 无命中）。我直接在主仓 import 模型跑：

```python
s = wb.make_h200_ring_theory()
s.predict(256*1024*1024, 8, "ring", credits=128, ber=0, collective="allreduce")
# → 1347.6 µs   ✓ 与论文/文档的 1347.65 µs 完全一致
```

单次 `predict()` 实测（Python 3，单核 Xeon 级 CPU）：

| 路径 | 实测 |
|---|---:|
| ring, BER=0 | **3.11 µs/call** |
| tree, BER=0 | 72.9 µs/call |
| tree, BER=1e-4 + LLR | 278 µs/call |
| tree, BER=1e-4 + FEC + LLR | 232 µs/call |
| tree, BER=1e-3 + FEC + LLR | **304 µs/call** |

cProfile 定位（200 次 predict）：

```
_bulk_fragment_count   58,200 calls   (291 次/predict)   ← 逐 fragment 的 Python 循环
_iceil                232,800 calls
```

`_bulk_fragment_count()` 的 docstring 自己写明：

> *"Mirrors the C++ fragment loops exactly: numChunks = max(lanes, ceil(wire/bulk_chunk)) ... a fragment is emitted only when BOTH its wire offset is inside the wire span AND its data offset is inside the data span"*

两条结论：

1. **论文的 20.5 µs 是 ring / BER=0 这条最便宜路径**；带 LLR 的 tree 路径慢 **10\~75 倍**。论文只报了一个数。
2. **surrogate 不是纯闭式 O(1)**，它按 fragment 数线性循环——它准的根本原因是**逐 fragment 复放 C++ 的发射循环**。所以真实加速比是 **10⁴\~10⁷**（不是固定 10⁵\~10⁶），取决于走哪条机制路径。

> 🔍 **这给 5.6 的"一小时"算术加了第三种、也是最可能的解释**：CPO 案例的扫描轴就是 BER 10⁻⁹\~10⁻³ + FEC + 重传，走的必然是 FEC/LLR 路径（232\~304 µs/算子）而不是 20.5 µs。按 `38,232 × 4,600 算子 × 250 µs ≈ 12 小时` 估，比论文的 "one hour" 多**一个数量级**，也比我 5.6 里推的 1.7\~5.3 h 更差。**"20.5 µs" 与 "one hour" 这两个数字不能同时成立。**

### 9.7 那么"精度不丢 + 效率提升"到底靠什么

把两仓合起来看，机制只有三层：

**(1) Φ 的形状是推导的。** `Φ_credit = max(1, BDP/cr)`、FEC 的 `N/K`、SACK 的"期望最大尝试次数"`E[A_max] = Σ_r [1−(1−p_u^r)^P]`、GBN 窗口 `min(C, C_bdp, P)`——这一层没有拟合。

**(2) 绝对水平每个 schedule 用 1\~2 个 back-fit 参数。** ring 177,000 B/µs（拟合 H200 实测）、tree 308,300 B/µs + 1.06 µs（拟合 ns-3 36 点）、fullmesh BW（拟合 ns-3 54 点）、nvls 535,500 B/µs（multicast 推导）。主仓还提供 `make_surrogate_from_wire()`，把前三者统一成**一个物理输入 + 三个 η**：`η_ring = 0.40`、`η_tree = 0.685`、`η_nvls = 1.20`（`450 GB/s × η` 分别给出 180,000 / 308,250 / 540,000 B/µs，与预设常数几乎重合）。

**(3) fragment 几何逐行复放 C++。** `_bulk_fragment_count` / `_spray_fragments` / `_switch_multicast_fragments` / `_nccl_wire_bytes`（`ceil(D/64)*128` 对应 `nccl-protocol-model.h` 的 `LL_LINE_SIZE=128` / `LL_DATA_PER_LINE=64`）。主仓 docstring 里甚至标着 *"codex round 23, finding 2"*——他们用 AI code review 做过逐轮对拍。

> **效率来自 O(packets × events) → O(fragments)**：一个 fragment 对应 C++ 的一次发射循环。ns-3 侧 128 GPU / 256 MB ring 实测 `endpointTxPackets = 2,080,768`、wall **32.85 / 32.30 / 32.70 s**（`artifacts/paper/runtime-scaling/runs.csv` 三次重复）；代理侧 3\~304 µs/call。
>
> **"精度不丢"的真相**：绝对水平被 1\~2 个参数钉在"背拟合的对象"上，形状由代码结构决定，残差全部落在结构没覆盖的机制上——tree 的 cut-through 积分、nvls 的 multicast 串行化——**正好就是误差 11% 的那两个**。所以它不是"既快又准"，而是**把误差精准地赶到两个 schedule 上去，再用一个跨 schedule 的均值（13.4%）把结构抹平**。

### 9.8 本节对前文的五处修正

| 位置 | 原文 | 修正 |
|---|---|---|
| 5.13 | 主仓最后 push 2026-11-25 | **2026-11-11**（比论文早 12 天），故 (b) 版本漂移的说法不成立，主要是 (a) 未验证 |
| 5.13 | 暗示两仓是"主仓 + 论文快照" | **已分叉**：主仓无 hardware profile / 无 SUE profile / 无 artifacts / 无 serving-metrics；AE 无 RDMA-PCIe 全栈 / 无 surrogate 单测 / 无 `doc/CALIBRATION.md` |
| 5.6 | 用 20.5 µs 推"一小时" | 20.5 µs 仅是 ring/BER=0 路径；BER 路径 232\~304 µs，把矛盾放大一个数量级 |
| 7.1-4 | "代理模型是白盒的，每个因子可追溯到机制" | 只对 **Φ 的形状**成立；tree / fullmesh 的**绝对水平是对 ns-3 的 back-fit**（主仓自认，AE 文档否认） |
| 4.4 | 代理 MAPE 13.4% 作为单一标量 | 应拆成 ring 1.9% / fullmesh 0.1% / tree 11.1% / nvls 11.8%，且 **nvls 是单向高估** |

---

## 十、参考

- **论文**：Yu Zhu et al., "Making Protocol Effects Explicit: LLM-to-Packet Simulation for Superpod Interconnect Exploration", HPCA 2027. [arXiv:2611.30191](https://arxiv.org/abs/2611.30191)
- **主仓库**：[github.com/Hazuyuki/ProtoBridge](https://github.com/Hazuyuki/ProtoBridge)（ns-3 fork，`src/gpu-cluster` 模块；最后 commit `e4b5a07`，2026-11-11）
- **评审制品**：[github.com/Hazuyuki/ProtoBridge-AE](https://github.com/Hazuyuki/ProtoBridge-AE)（含 `artifacts/paper/REPORT.md`、`results.csv`、`RISKS.md`、逐图复现脚本；最后 commit `68c3d27`，2026-11-27）
- **本文引用的 AE 仓内关键中间结果**：
  - `artifacts/paper/figures/fidelity-summary.json` — 34 配置逐配置 MAPE
  - `artifacts/paper/results.csv` — 论文数值 vs 复现值对照（含 MLP 的 False）
  - `artifacts/paper/fig12/plotdata_panel_a.csv` — 代理与 4 个基线（含平凡基线）
  - `artifacts/paper/simai/e2e.csv` — 端到端 9 配置逐点误差
  - `artifacts/paper/cpo/operations/operation_summary.csv` — Fig. 17 的 270 次算子测量
  - `artifacts/paper/published/fig16-curve.csv` — 内存池带宽/延迟敏感性曲线
  - `artifacts/paper/published/fig18.csv` — CPO 的 54 个 BER×通道×速率格子
  - `artifacts/paper/runtime-scaling/runs.csv` — ns-3 单算子 wall time（128 GPU / 256 MB）
  - `configs/protocol_profiles/sue-200g.profile` — 50 行 SUE 协议配置（**主仓无此文件**）
  - `doc/paper/experiments/WHITEBOX_SURROGATE.md` — ⚠️ 声称 "zero fitted constants"，与主仓文档矛盾
  - `doc/paper/experiments/exp3_surrogate/scripts/unified_analytic_surrogate_v2.py` — 产出 Fig. 12 的 13.43%
- **本文引用的主仓内关键文件**（第九章核验用，**AE 仓均无**）：
  - `surrogate/theory/whitebox_surrogate_v2.py` — 论文 Eq.(1)/Eq.(4) 的实现，2,669 行
  - `surrogate/test/test_theory.py` — 1,768 行单测（对 ns-3 baseline 只断言 0.3×\~2.0× 的物理合理带）
  - `surrogate/calibration/h200_ring4_ar_baseline.json` — 27 个 ns-3 观测（4 GPU、64 KiB\~1 GiB、3 seed）
  - `doc/CALIBRATION.md` — **锚定方式的权威说明**（tree/fullmesh 是 fit to ns-3）
  - `doc/SURROGATE.md` — 机制方程与 `make_surrogate_from_wire()` 的 η 因子
  - `configs/calibration/tree_calib.json` / `fullmesh_calib.json` / `tree_sweep.csv` — 拟合数据
  - `examples/gpu-cluster/surrogate_ns3_consistency.json` — 四个 preset 的跨 schedule 一致性（本节 9.5 的表）
  - `test/parity/` — 21 个调用 ns-3 二进制的对齐测试

### 相关笔记

- [[Knowledge/论文分析/推理系统/LLM推理系统深度综述]] — 本文在整个 serving 仿真谱系里的位置（补上"互连/协议"这一维）
- [[Knowledge/论文分析/推理系统/Vidur 深度技术分析]] — 请求级 serving 仿真的对标物；本文把系统层外包给它所处的生态
- [[Knowledge/论文分析/推理系统/LLMServingSim 2.0 技术分析]] — 0.95% 精度的另一条路（硬件+算子级），与本文的包级路线正交
- [[Knowledge/论文分析/推理系统/Charon 统一训练推理仿真器 深度技术分析]] — 同样是"复用已有后端 + 加一层抽象"，可对比两种抽象策略的代价
- [[Knowledge/论文分析/芯片建模/BookSim 2.0 技术分析]] — 周期精确 NoC 仿真，本文在 Related Work 里明确说它"缺协议机制，不适合 scale-up"
- [[Knowledge/论文分析/训练系统/Chakra 技术分析]] — 本文复用的系统层执行图标准
- [[Knowledge/论文分析/缓存系统/Tair KVCache & HiSim 分析]] — Case Study I 的内存池与 KV 分层是同一问题的另一侧
- [[Knowledge/业界动态分析/OpenAI MRC 超级计算机网络协议深度分析]] — 超节点协议之争的产业侧视角，可与本文的"协议效应必须显式建模"互为印证
