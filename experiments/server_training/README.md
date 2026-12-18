# Server Training Pipeline (`exp/server-training`)

本目录用于服务器端的端到端实验流水线：**数据 Rollout → LoRA 后训练 → `eval_100` 评测 → 自动汇总结论 Markdown 并推回 Git**。

## 目录约定（代码与大文件严格分离）

- **Git 跟踪区**：`~/workspace/zrp/CoT_Gen`（分支 `exp/server-training`）
  - 脚本：`experiments/server_training/`
  - 评测结果（仅轻量 `metrics.json`）：`experiments/server_training/results/<run_name>/`
  - 自动生成的结论文档：`docs/conclusions/<date>_<run_name>_eval100.md`
- **仓库外大文件与缓存区**：`~/tmp_cache/`（不进 Git，随时可清理）
  - 学生基座权重：`~/tmp_cache/models/Qwen3.5-9B`（唯一一份，约 18 GB）
  - 生成数据：`~/tmp_cache/data/<date>_<teacher_model>_<n>/`（如 `2026-12-18_qwen3.5-397b-a17b_2k/`）
  - 训练产出（仅最终 LoRA adapter ~200 MB）：`~/tmp_cache/runs/<date>_<teacher_model>_<n>/lora/`
- **API 密钥**：仅存于仓库外 `~/.config/cot_gen/fal.key`（权限 `600`，绝不入库）。

## 安全红线
- 仅使用指定空闲 GPU（如 `CUDA_VISIBLE_DEVICES=5`），严禁触碰线上常驻服务卡；
- 每次启动前自动检查 `/` 剩余空间（必须 `>= 220 GB`）；
- 训练只保存最终 LoRA adapter（不存 optimizer state，不合并 18 GB 全参权重）。

## 运行顺序
```bash
# 0. 准备测试集与 eval_100 清单（仅需执行一次）
python experiments/server_training/00_download_test_data.py

# 1–3. 全流程一键后台执行（确认后再启动）
nohup bash experiments/server_training/run_pipeline.sh > ~/tmp_cache/runs/pipeline.log 2>&1 < /dev/null &
```
