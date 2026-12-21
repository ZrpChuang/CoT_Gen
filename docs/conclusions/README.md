# 结论与分析文档总索引

本目录统一收拢后续的新增结论、数据分析与文献调研文档，并汇总仓库内各历史结论入口，方便一站查找。

> 安全边界：本仓库为公开 GitHub 仓库，本目录仅保存脱敏后的研究结论与聚合统计，不包含服务器 IP、SSH/堡垒机配置、API Key 或私有数据原文。

## 新增结论与调研（`docs/conclusions/`）

| 日期 | 文档 | 核心内容 |
|---|---|---|
| 2026-12-19 | [2026-12-18_qwen3.5-397b-a17b_2k_eval100.md](2026-12-18_qwen3.5-397b-a17b_2k_eval100.md) | 同代大教师 `Qwen3.5-397B-A17B` 2K Long-CoT LoRA SFT 验收结论（Arena-Hard **+4.92**、MultiChallenge 持平、IFEval 未截断 96.5%、初始 Loss 0.59 实证 Policy Gap 缩小） |
| 2026-12-18 | [2026-12-18_cot_length_and_data_review.md](2026-12-18_cot_length_and_data_review.md) | 原生 CoT vs 构造 CoT 长度对比、**Off-Policy Length Gap 论文实证素材**、10K 数据质量复盘、LoRA 稳定性排查 |
| 2026-12-18 | [2026-12-18_domain_cot_survey.md](2026-12-18_domain_cot_survey.md) | 四大 Domain（可验证推理 / 严格指令遵循 / 开放写作 / 通用对话）CoT 构造文献调研与方案/Baseline 重新选型 |

## 历史实验结论入口（仓库既有文档）

| 主题 | 文档路径 | 说明 |
|---|---|---|
| 基座模型评测结论 | [test_scripts/Base_model_result_conclusion.md](../../test_scripts/Base_model_result_conclusion.md) | 5 个基座模型 × 4 benchmark，含 27B effort 对照 |
| 4K 逆向 CoT 总表（历史） | [baseline_method/docs/RESULTS.md](../../baseline_method/docs/RESULTS.md) | 旧 4,175 条数据的 NEU/SUP/AUG-SUP/SSR 成绩 |
| 4K 训练复核与学习率对照 | [baseline_method/docs/TRAINING_REVIEW.md](../../baseline_method/docs/TRAINING_REVIEW.md) | 4K 退化审计、LR `1e-4` vs `1e-5` 对照、事后点评风险词面筛查 |
| 10K 首批训练完整复盘 | [baseline_method/docs/reviews/2026-10-25_10k_training/REVIEW.md](../../baseline_method/docs/reviews/2026-10-25_10k_training/REVIEW.md) | 2026-10-25 首批 10K 四方法 9B 训练曲线、退化归因与统计证据 |
| 10K 训练数据抽样阅读 | [baseline_method/docs/reviews/2026-10-25_10k_training/SAMPLES.md](../../baseline_method/docs/reviews/2026-10-25_10k_training/SAMPLES.md) | 27 组样本人工定性 review 与 5 组失败案例对照 |
| 9B CoT 格式/NLL 研究结论 | [auto_research/pattern_20261004/RESULTS.md](../../auto_research/pattern_20261004/RESULTS.md) | screen100、confirm200 与部分四基准终评结果 |
