# 论文主实验与方法定型计划（Policy-Aligned Reverse CoT）

- **日期**：2026-12-25（执行启动：2026-12-27）
- **核心叙事**：跨家族最强模型逆向构造 CoT（NEU/SUP/AUG-SUP/SSR）均导致 Long-CoT 小模型灾难性退化，根因在于 **Off-Policy Reasoning Gap（分布 NLL 错位 + 思考长度坍塌）**；同代大教师（`Qwen3.5-397B-A17B`）仅用 2K 样本即实现三项基准全面正增益（初始 loss 从 `1.80` 降至 `0.59`）。由此提出 **Critique-Guided On-Policy Self-Rollout**：解耦“强模型提供关键洞见/黄金标准”与“学生按自身原生 Policy 独立推理与作答”。

---

## 统一控变量口径
- **题库**：冻结的 `prompts_2k_seed20261218.jsonl`
- **基座与训练**：`Qwen/Qwen3.5-9B` + BF16 LoRA（`r=16, alpha=32, all-linear, LR=1e-5, global_batch=32, max_seq_len=8192, 1 epoch`）
- **评测口径**：冻结的 `eval_100`（`IFEval` / `MultiChallenge` / `Arena-Hard v2`，统一 `max_new_tokens=16384`，裁判 `openai/gpt-6.2-sol`）

---

## 分阶段执行路线

### Phase 0：收尾已有 B3 与补齐同口径 B0
1. 收尾 **B3（同代 `Qwen3.5-397B` 2K）** `Arena-Hard v2 (16K)` 剩余 18 题（`IFEval 94.00`、`MultiChallenge 57.00` 已完成）。
2. 补跑 **B0（`Qwen3.5-9B BASE`）** 同口径 `eval_100 @ 16K`。

### Phase 1：30 题方法定型探针（Go / No-Go 门控，脚本 `04_probe_30_policy_aligned.py`）
- 在 30 道高区分度样本上对比：`P-GPT-Long`、`P-Direct`（看完整 $y^*$）、`P-Critique`（9B 先做 → GPT 只给 2–4 条缺失洞见 → 9B 独立重做）、以及 `P-Critique + Splice GPT Answer`（验证答案段 Policy Gap）。
- **核心验收指标**：难题追平率（≥65%）、思考长度（2K–4K tok 不缩水）、无条件前向 NLL（`0.4–0.7`）、Bridge Gain $\Delta \log \pi_0(y^* \mid x, c)$ 与后验泄露率。

### Phase 2：核心 2K 控变量主表（Table 1 + Figure 1）
| 组别 | 名称 | 答案来源 | CoT 来源 | 验证目标 |
|---|---|---|---|---|
| **B0** | `Qwen3.5-9B BASE` | — | — | 同口径基座下界 |
| **B1** | `GPT Reverse-CoT (Short)` | GPT 黄金答案 | 旧 10K 切同批 2K 短 CoT | 排除 `LR=1e-4` 混淆 |
| **B2** | `GPT Reverse-CoT (Long)` | GPT 黄金答案 | GPT 逆向不限长 CoT | 排除“仅长度太短”混淆 |
| **B3** | `Same-Family Rollout` | Qwen3.5-397B | Qwen3.5-397B 原生 rollout | 同代强教师参照（已完成） |
| **M1** | **Ours: Critique-Guided On-Policy** | 9B 消化洞见后自生成 | 9B 原生自生成 + 双门控 | 不依赖同代 400B 教师，目标持平/超越 B3 |

### Phase 3：关键消融与顶会加固
- 消融 1：`M1-Splice-GPT-Ans`（硬拼 GPT 原文答案 vs 9B 自生成答案）
- 消融 2：`M1-No-NLL-Filter`（去双门控）
- 扩量（5K）或第二个开源基座模型复现
