# 不同 Domain 的 CoT 构造调研与方案 / Baseline 重新选型

- **日期**：2026-12-18
- **背景**：结合 10K 复盘发现的跨 benchmark 表现分化（EQ 微涨、IFEval / MultiChallenge / ArenaHard 大幅退化），调研 2024–2026 年不同 domain 的 CoT 构造与逆向推理代表工作，重新挑选研究方向与 baseline。

---

## 1. 四大 Domain 的 CoT 构造范式对比

| Domain | 代表任务 / 基准 | 核心痛点 | 主流构造方法（2024–2026） | 代表论文 |
|---|---|---|---|---|
| **1. 可验证推理（Math / Code / Logic）** | MATH500、AIME25、GPQA-Diamond、LiveCodeBench | 长链路误差累积、局部最优；但**具备确定性 verifier**（答案比对 / 单测执行）。 | ① 正向搜索 + 执行校验（MCTS、代码执行验证、Best-of-N）；② 双向/逆向约束搜索空间（先预测目标态再正向推导、反推前提）；③ 结合负样本轨迹做对比蒸馏。 | **RFF** (arXiv:2506.03673)、**REVTHINK** (arXiv:2411.19865)、**HBLR** (arXiv:2512.03360)、**REDI** (2025)、**CoTEvol** (2026)、**Trace Inversion** (arXiv:2603.07267) |
| **2. 严格指令遵循（Constraint / Multi-turn IF）** | IFEval、MultiChallenge、M-IFEval、SysBench | **“懒推理 / 只计划不执行”**（思考里写了要遵守约束但正文未落实）；过度思考也会破坏简洁约束。 | ① **Preview + Self-Checking**：在 `<think>` 中显式写入草稿预览与逐条约束自检；② 程序化规则校验器拒绝采样；③ **长短 CoT 混合（LS-Mixture）**平衡效果与长度。 | **Light-IF** (AAAI 2026)、**LS-Mixture SFT** (2025–2026)、**CoT-Self-Instruct** (2025) |
| **3. 开放式写作 / 创意生成（Open-Ended Writing）** | LongBench-Write、HelloBench、WritingBench | **无确定性 verifier**，RL 缺少可靠奖励；正向蒸馏受限于教师创意上限。 | ① **无梯度逆向搜索（REER）**：从高质量成品出发，以困惑度为信号做局部编辑搜索，反推类人构思与反思轨迹；② 大纲-展开式规划。 | **REER / DeepWriter** (arXiv:2509.06160) |
| **4. 通用开放域对话（General Chat / EQ / Subjective QA）** | ArenaHard-v2、WildBench、AlpacaEval2、EQ-Bench 3 | **后验合理化（Post-hoc Rationalization）**导致训推不一致；且请求高度异构，统一模板易造成简单题过度思考、难题思考不足。 | ① **结构解耦逆向 CoT（SSR / SSR-D）**：先抽不含答案的抽象骨架，再按骨架重构完整推理并蒸馏；② 模型奖励驱动思考（TPO / RLMT）；③ 无外部奖励自监督（OSFT / RLIF / OPSD）。 | **SSR** (arXiv:2602.14469, ICML 2026)、**RLMT** (arXiv:2509.20357)、**TPO** (arXiv:2410.10630)、**Intuitor / RLIF** (2026)、**Online SFT** (2025)、**SFTProbe** (2026) |

---

## 2. 三条可选研究路线与对应 Baseline

### 方案 A：面向异构 Domain 的自适应逆向 CoT 构造（Domain-Adaptive Reverse CoT）
- **核心立意**：揭示“统一逆向 CoT 模板在异构开放域上失效”的现象（10K 复盘结果可直接作为 Motivation 实证），提出按任务类型路由的分域构造协议（约束型配草稿+自检、推导型配完整验证、开放/情商型配骨架解耦、简单题配短思考），并结合学生分布对齐过滤。
- **Baseline**：`BASE`、`Answer-only SFT`、`NEU`、对齐原论文附录 F 的 `SSR`、`LS-Mixture` / `Random-Format`。
- **评测集**：沿用现有 4 域内（IFEval、MultiChallenge、EQ-Bench 3、ArenaHard-v2）+ 2 规则 OOD（GPQA-Diamond、AIME25）。

### 方案 B：聚焦“复杂指令遵循 / 多轮约束”域的逆向 CoT
- **核心立意**：针对强约束与多轮任务中逆向 CoT 易退化为“事后复述约束”的问题，结合程序化规则校验器构造带**草稿预览 → 发现违规 → 回溯修正（`EVAL/BTRK`）**的可验证逆向轨迹。
- **Baseline**：`BASE`、`Answer-only SFT`、`NEU`、`SSR`、正向拒绝采样（Light-IF 风格）。
- **评测集**：IFEval、MultiChallenge、FollowBench / ComplexBench（规则打分占比高，裁判 API 成本最低）+ 1 个通用防退化基准。

### 方案 C：学生分布感知的逆向 CoT 筛选与重塑（Student-Aligned Reverse CoT）
- **核心立意**：解决教师逆向 CoT 与学生原生 `<think>` 分布错位（Off-Policy Mismatch）导致的退化，结合低答案锚定与学生条件似然（NLL / 困惑度）联合筛选或重写，主打 2K–5K 小数据高效打赢全量数据。
- **Baseline**：`BASE`、`NEU`、`SSR`、`Random Subsample`、`Length-Matched`、`Perplexity-Only`。

---

## 3. 选型对比

| 维度 | 方案 A（分 Domain 自适应） | 方案 B（聚焦指令遵循/多轮） | 方案 C（学生分布对齐/筛选） |
|---|---|---|---|
| 复用现有 `CoT_Gen` 资产 | 最高（几乎全复用） | 高（复用 IFEval/MC + 训练） | 高（复用四基准 + NLL 代码） |
| 评测裁判 API 成本 | 中 | **最低**（规则打分为主） | 中低（小数据 2K–10K） |
| 出干净正结果的把握 | 较高 | **最高** | 中 |
| 核心论文卖点 | 统一模板失效实证 + 分域解耦 | 补齐逆向 CoT 在强约束自检的空白 | 小数据高效率 + off-policy 机制 |
