# 原生 CoT 与构造 CoT 长度对比及 10K 数据复盘结论

- **日期**：2026-12-18
- **证据来源**：[data_statistics.json](../../baseline_method/docs/reviews/2026-10-25_10k_training/evidence/checks/data_statistics.json)、[evaluation_length_comparison.json](../../baseline_method/docs/reviews/2026-10-25_10k_training/evidence/checks/evaluation_length_comparison.json)、[quality_flags.json](../../baseline_method/docs/reviews/2026-10-25_10k_training/evidence/checks/quality_flags.json)、[ssr_structure.json](../../baseline_method/docs/reviews/2026-10-25_10k_training/evidence/checks/ssr_structure.json)、[SAMPLES.md](../../baseline_method/docs/reviews/2026-10-25_10k_training/SAMPLES.md)、[training.json](../../baseline_method/docs/reviews/2026-10-25_10k_training/evidence/training/training.json)

---

## 1. 核心结论

1. **短思考监督导致思考长度 1:1 坍塌（主因）**：受训基座 `Qwen3.5-9B` 原生是重度 Long-CoT 模型（思考均值 **11,054–15,784 字节**），而 10K 构造 CoT 均值仅 **365–701 字符**（仅为原生的 **1/20–1/40**）。微调后，模型在评测时的思考长度被精准压缩到与构造数据几乎相同的水平，导致强依赖长思考与过程自检的 IFEval、MultiChallenge、ArenaHard 全面崩塌。
2. **不是 LoRA 数值不稳定，而是“高 LR 加重遗忘 + 训练目标本身有偏”**：
   - 训练 loss 平滑下降（`1.76–1.87 → 1.15–1.26`），最大 `grad_norm` 仅 `0.63–0.78 < 1.0`，无数值发散。
   - 历史 4K 对照证明将 LR 从 `1e-4` 降至 `1e-5` 可大幅恢复分数（ArenaHard `3.01 → 11.72` 接近 BASE `12.64`，IFEval `73.38 → 81.15`），但即便在 `1e-5` 下 IFEval 与 MultiChallenge 仍低于 BASE 10–15 分，说明训练数据目标本身是根本瓶颈。
3. **结论**：当前 10K 短说明数据（`solution_summary_v1`）**不适合作为论文主实验数据**，需按领域重新设计构造协议，使 CoT 长度、结构与受训模型原生思考分布及任务需求对齐。

---

## 2. 长度对比总表：原生 BASE vs 构造 10K vs 训后学生

### 2.1 均值对比

| 模型 / 方法 | 构造训练 CoT 均值 | 构造答案均值 | IFEval 思考均值 | MultiChallenge 思考均值 | EQ-Bench 3 思考均值 | ArenaHard-v2 思考均值 |
|---|---:|---:|---:|---:|---:|---:|
| **Qwen3.5-9B BASE（原生）** | — | — | **14,954 B** | **14,073 B** | **11,054 B** | **15,784 B** |
| **NEU** | 448 chars | 2,201 chars | 411 B (÷36.4) | 596 B (÷23.6) | 833 B (÷13.3) | 586 B (÷26.9) |
| **SUP** | 385 chars | 2,201 chars | 359 B (÷41.7) | 478 B (÷29.5) | 656 B (÷16.8) | 514 B (÷30.7) |
| **AUG-SUP** | 365 chars | 2,201 chars | 339 B (÷44.1) | 455 B (÷30.9) | 586 B (÷18.9) | 485 B (÷32.5) |
| **SSR** | 701 chars | 2,201 chars | 700 B (÷21.4) | 915 B (÷15.4) | 1,213 B (÷9.1) | 962 B (÷16.4) |

### 2.2 中位数与最终答案长度对比（评测集）

| 模型 / 方法 | IFEval 思考中位数 | MultiChallenge 思考中位数 | EQ-Bench 3 思考中位数 | EQ-Bench 3 答案均值 | ArenaHard 思考中位数 |
|---|---:|---:|---:|---:|---:|
| **BASE（原生）** | **13,059 B** | **11,131 B** | **8,832 B** | 5,164 B | **11,305 B** |
| **NEU** | 387 B | 585 B | 818 B | 6,867 B | 558 B |
| **SUP** | 349 B | 477 B | 665 B | 6,994 B | 493 B |
| **AUG-SUP** | 321 B | 457 B | 588 B | 5,940 B | 468 B |
| **SSR** | 681 B | 915 B | 1,189 B | 7,797 B | 915 B |

**关键观察：**
- **长度比例反转**：原生 BASE 在四个 benchmark 上思考长度是答案的 **2–12 倍**；构造 10K 数据中思考长度反而是答案的 **1/6–1/3**。
- **精准锚定**：以 IFEval 为例，构造数据均值（`448 / 385 / 365 / 701`）与训后输出均值（`411 / 359 / 339 / 700`）几乎 1:1 对应。
- **为何唯独 EQ-Bench 3 微涨**：EQ 更偏重最终回复的共情表达与篇幅（训后 EQ 答案均值从 `5,164 B` 涨至 `5,940–7,797 B`）；而 IFEval / MultiChallenge / ArenaHard 需要长 `<think>` 完成草稿试写、逐条约束核对与纠错。

---

## 3. 10K 构造数据的 4 个核心质量问题

1. **用“事后解题摘要”冒充 `<think>`**：
   - 生成策略 `solution_summary_v1` 限制 2–5 句、≤200 词，产出高层次计划/总结，缺少草稿推演与自检。
   - 失败案例（[SAMPLES.md](../../baseline_method/docs/reviews/2026-10-25_10k_training/SAMPLES.md) 中 ID `1040 / 1069 / 1082`）显示：模型在 `<think>` 里写出“限制大写词 / 包含关键词 / 加分隔符”，但最终正文并未执行——学到了**复述计划**，丢掉了**执行与自检**。
2. **SSR 骨架退化为单一 `[PLAN]` 提纲**：
   - 10,000 条 SSR 共 30,708 个标签，其中 `[PLAN]` 占 **30,195 个（98.33%）**；`[EVAL]` 仅 254、`[INFR]` 仅 54、**`[RFLX]` 和 `[BTRK]` 均为 0**；`reason` 全部被压缩为 1 段，与原论文附录 F（6–12 步、多类功能标签、逐段展开）偏离极大。
3. **质量过滤未拦截低质与错标样本**：
   - `3,550 / 10,000`（35.5%）含 `uncertain_external_facts` 标记；`3,529 / 10,000`（35.3%）含 `with_quality_issues` 标记，均未过滤即进入训练。
   - 标为 `code` 的 2,715 条样本中，有 **1,177 条（43.4%）不含任何代码块**（实为系统咨询或泛议题）。
4. **领域、轮次与语言分布失衡**：
   - **87.3%**（8,727 条）为单轮对话，不利于多轮记忆与约束保持（MultiChallenge）；
   - **52.9%**（5,292 条）属于 `other`（包含大量简单问候/闲聊也被强行配 CoT）；`instruction_following` 仅占 **6.6%**（662 条）；
   - 语言分布极杂：英语 51.6%、波兰语 10.4%（1,036 条）、`und` 未识别 8.7%、俄语 6.8%、中文 5.5%。

---

## 4. 下一步构造与验证原则

1. **先做 2K 级控制实验验证机制**：
   - 用 BASE 原生正确长 CoT（on-policy 自蒸馏）+ `LR=1e-5` LoRA 跑对照，彻底隔离“训练配方问题”与“数据构造问题”。
2. **按 Domain 分层构造 CoT，禁止统一短摘要模板**：
   - 约束遵循/多轮类：强制保留草稿预览 + 逐条约束自检（`EVAL/BTRK`），结合程序化规则校验过滤；
   - 逻辑/数学/代码类：保留完整中间推导与验证；
   - 开放对话/情商类：解耦答案依赖（完整版 SSR / 困惑度筛选），同时避免简单闲聊强行灌水；
   - 严格剔除 `with_quality_issues` 及无信息量的问候噪声。
