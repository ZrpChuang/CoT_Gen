#!/usr/bin/env python3
"""Phase 1 (30-prompt) probe: compare P-GPT-Long vs P-Direct vs P-Critique on Policy Gap (NLL), length, catch-up rate, and leakage."""
import argparse
import concurrent.futures as cf
import json
import os
from pathlib import Path
import random
import re
import statistics
import time

import httpx
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
FAL_URL = "https://fal.run/openrouter/router/openai/v1/responses"
LEAK_RE = re.compile(
    r"(reference answer|gold answer|provided answer|given answer|according to the feedback|based on the critique|"
    r"as noted in the feedback|previous attempt|my earlier answer|参考答案|标准答案|根据提示|根据反馈|之前的回答)",
    re.I,
)


def load_fal_key(key_path: Path) -> str:
    return os.environ.get("FAL_KEY", "").strip() or key_path.read_text().strip()


def call_fal(fal_key: str, model: str, messages: list[dict], max_output_tokens: int = 4096) -> dict:
    payload = {"model": model, "input": messages, "max_output_tokens": max_output_tokens}
    last_err = None
    for attempt in range(5):
        try:
            with httpx.Client(timeout=httpx.Timeout(180.0, connect=30.0)) as client:
                r = client.post(
                    FAL_URL,
                    headers={"Authorization": f"Key {fal_key}", "Content-Type": "application/json"},
                    json=payload,
                )
            if r.status_code in (429, 500, 502, 503, 504):
                last_err = f"HTTP {r.status_code}"
                time.sleep(min(2 ** attempt * 3, 30))
                continue
            r.raise_for_status()
            body = r.json()
            ans = "\n".join(
                c.get("text", "")
                for item in body.get("output", [])
                if item.get("type") == "message"
                for c in (item.get("content") or [])
                if isinstance(c, dict)
            ).strip()
            cost = float((body.get("usage") or {}).get("cost") or 0.0)
            return {"text": ans, "cost": cost}
        except Exception as e:
            last_err = repr(e)
            time.sleep(min(2 ** attempt * 3, 30))
    raise RuntimeError(f"FAL call failed: {last_err}")


def split_think(text: str) -> tuple[str, str]:
    if "</think>" in text:
        pre, post = text.split("</think>", 1)
        return pre.replace("<think>", "", 1).strip(), post.strip()
    return "", text.strip()


def load_jsonl_map(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    out = {}
    for l in path.read_text().split("\n"):
        if l.strip():
            r = json.loads(l)
            out[str(r["id"])] = r
    return out


def append_jsonl(path: Path, row: dict):
    with path.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


class StudentEngine:
    def __init__(self, base_dir: str):
        self.tok = AutoTokenizer.from_pretrained(base_dir, trust_remote_code=True)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id
        self.model = AutoModelForCausalLM.from_pretrained(
            base_dir, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0}, trust_remote_code=True
        )
        self.model.eval()

    @torch.inference_mode()
    def generate_batch(self, batch_msgs: list[list[dict]], max_new_tokens: int = 8192, temperature: float = 0.6) -> list[dict]:
        prompts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in batch_msgs]
        inp = self.tok(prompts, return_tensors="pt", padding=True).to(self.model.device)
        in_len = inp["input_ids"].shape[1]
        out = self.model.generate(
            **inp,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0),
            temperature=temperature if temperature > 0 else None,
            top_p=0.95 if temperature > 0 else None,
            eos_token_id=self.tok.eos_token_id,
            pad_token_id=self.tok.pad_token_id,
        )
        res = []
        for row_ids in out:
            valid = row_ids[in_len:].tolist()
            while valid and valid[-1] in (self.tok.eos_token_id, self.tok.pad_token_id):
                valid.pop()
            raw = self.tok.decode(valid, skip_special_tokens=True)
            reason, ans = split_think(raw)
            rtok = len(self.tok(reason, add_special_tokens=False)["input_ids"]) if reason else 0
            res.append({"reasoning": reason, "answer": ans, "output_tokens": len(valid), "reasoning_tokens": rtok})
        return res

    @torch.inference_mode()
    def span_nll(self, prefix_text: str, target_text: str, max_len: int = 8192) -> float | None:
        if not target_text.strip():
            return None
        p_ids = self.tok(prefix_text, add_special_tokens=False)["input_ids"]
        t_ids = self.tok(target_text, add_special_tokens=False)["input_ids"]
        if not t_ids:
            return None
        ids = (p_ids + t_ids)[:max_len]
        start = min(len(p_ids), len(ids))
        if len(ids) - start < 2:
            return None
        x = torch.tensor([ids], dtype=torch.long, device=self.model.device)
        logits = self.model(input_ids=x).logits[0, start - 1 : -1, :]
        tgt = x[0, start:]
        loss = F.cross_entropy(logits.float(), tgt, reduction="mean")
        return float(loss.item())

    def score_trace(self, user_prompt: str, reasoning: str, answer: str, gold_answer: str) -> dict:
        chat_prefix = self.tok.apply_chat_template(
            [{"role": "user", "content": user_prompt}], tokenize=False, add_generation_prompt=True
        )
        think_block = f"<think>\n{reasoning}\n</think>\n" if reasoning else "<think>\n\n</think>\n"
        cot_nll = self.span_nll(chat_prefix, think_block) if reasoning else None
        full_nll = self.span_nll(chat_prefix, think_block + answer)
        base_gold_nll = self.span_nll(chat_prefix + "<think>\n\n</think>\n", gold_answer)
        cond_gold_nll = self.span_nll(chat_prefix + think_block, gold_answer)
        bridge_gain = (base_gold_nll - cond_gold_nll) if (base_gold_nll is not None and cond_gold_nll is not None) else None
        leaked = bool(LEAK_RE.search(reasoning or ""))
        return {
            "cot_nll": round(cot_nll, 4) if cot_nll is not None else None,
            "full_nll": round(full_nll, 4) if full_nll is not None else None,
            "bridge_gain": round(bridge_gain, 4) if bridge_gain is not None else None,
            "leaked": leaked,
        }


def judge_vs_gold(fal_key: str, judge_model: str, prompt: str, cand: str, gold: str) -> dict:
    jp = (
        "Compare Candidate Answer against Gold Reference Answer for the User Prompt.\n"
        "Judge whether Candidate Answer matches or exceeds Gold Reference Answer in correctness, completeness, and instruction following.\n"
        f"<USER_PROMPT>\n{prompt}\n</USER_PROMPT>\n\n"
        f"<GOLD_ANSWER>\n{gold}\n</GOLD_ANSWER>\n\n"
        f"<CANDIDATE_ANSWER>\n{cand}\n</CANDIDATE_ANSWER>\n\n"
        "First give a 1-sentence reason, then end with VERDICT: PASS (matches/exceeds gold) or VERDICT: FAIL (clearly weaker/missing key points)."
    )
    out = call_fal(fal_key, judge_model, [{"role": "user", "content": jp}], max_output_tokens=512)
    m = re.findall(r"VERDICT:\s*(PASS|FAIL)", out["text"].upper())
    return {"passed": bool(m and m[-1] == "PASS"), "raw": out["text"], "cost": out["cost"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts-file", default=str(ROOT / "experiments/server_training/prompts_2k_seed20261218.jsonl"))
    ap.add_argument("--base-dir", default=str(Path.home() / "tmp_cache/models/Qwen3.5-9B"))
    ap.add_argument("--frontier-model", default="openai/gpt-6.2-sol")
    ap.add_argument("--fal-key-file", default=str(Path.home() / ".config/cot_gen/fal.key"))
    ap.add_argument("--out-dir", default=str(Path.home() / "tmp_cache/runs/probe30_policy_aligned"))
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--max-new-tokens", type=int, default=8192)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fal_key = load_fal_key(Path(args.fal_key_file))
    total_cost = 0.0

    # 1. Sample 30 substantive prompts deterministically
    all_rows = [json.loads(l) for l in Path(args.prompts_file).read_text().split("\n") if l.strip()]
    cand_rows = [r for r in all_rows if len(r["prompt"]) >= 120]
    rng = random.Random(20261227)
    probe = rng.sample(cand_rows, min(args.n, len(cand_rows)))
    (out_dir / "probe_prompts.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in probe) + "\n")
    print(f"[probe30] selected {len(probe)} prompts", flush=True)

    # 2. Frontier Gold Answer y* + P-GPT-Long Reverse CoT (API, concurrent)
    gold_path = out_dir / "01_frontier_gold_and_gptlong.jsonl"
    gold_map = load_jsonl_map(gold_path)
    todo_gold = [r for r in probe if str(r["id"]) not in gold_map]
    if todo_gold:
        def gen_gold(r):
            g = call_fal(fal_key, args.frontier_model, [{"role": "user", "content": r["prompt"]}], max_output_tokens=4096)
            rc_prompt = (
                "Write a thorough, step-by-step internal thinking trace (drafting, checking constraints, verifying edge cases) "
                "that naturally leads to the Final Answer below for the User Prompt. Do NOT mention that the answer was provided.\n\n"
                f"<USER_PROMPT>\n{r['prompt']}\n</USER_PROMPT>\n\n<FINAL_ANSWER>\n{g['text']}\n</FINAL_ANSWER>"
            )
            rc = call_fal(fal_key, args.frontier_model, [{"role": "user", "content": rc_prompt}], max_output_tokens=4096)
            return {
                "id": str(r["id"]),
                "prompt": r["prompt"],
                "gold_answer": g["text"],
                "gpt_long_cot": rc["text"],
                "cost": round(g["cost"] + rc["cost"], 6),
            }
        with cf.ThreadPoolExecutor(max_workers=6) as pool:
            for row in pool.map(gen_gold, todo_gold):
                append_jsonl(gold_path, row)
                gold_map[row["id"]] = row
                total_cost += row["cost"]
        print(f"[probe30] frontier gold+gptlong done ({len(gold_map)}/{len(probe)}), cost=${total_cost:.3f}", flush=True)

    # 3. Load student Qwen3.5-9B once for all local generations + NLL scoring
    stu = StudentEngine(args.base_dir)

    # 3a. Student initial unguided rollout (c0, y0)
    s0_path = out_dir / "02_student_init.jsonl"
    s0_map = load_jsonl_map(s0_path)
    todo_s0 = [r for r in probe if str(r["id"]) not in s0_map]
    for i in range(0, len(todo_s0), args.batch_size):
        chunk = todo_s0[i : i + args.batch_size]
        outs = stu.generate_batch([[{"role": "user", "content": r["prompt"]}] for r in chunk], max_new_tokens=args.max_new_tokens)
        for r, o in zip(chunk, outs):
            row = {"id": str(r["id"]), **o}
            append_jsonl(s0_path, row)
            s0_map[row["id"]] = row
        print(f"[probe30] s0 {len(s0_map)}/{len(probe)}", flush=True)

    # 3b. Judge s0 vs gold & generate Critique (2-4 concise missing insights, NO full answer!)
    crit_path = out_dir / "03_s0_judge_and_critique.jsonl"
    crit_map = load_jsonl_map(crit_path)
    todo_crit = [r for r in probe if str(r["id"]) not in crit_map]
    if todo_crit:
        def run_crit(r):
            rid = str(r["id"])
            gold = gold_map[rid]["gold_answer"]
            y0 = s0_map[rid]["answer"]
            j0 = judge_vs_gold(fal_key, args.frontier_model, r["prompt"], y0, gold)
            critique = ""
            ccost = j0["cost"]
            if not j0["passed"]:
                cp = (
                    "Compare Student Answer against Gold Answer for the User Prompt.\n"
                    "List ONLY 2 to 4 concise, concrete bullet points of missing key insights, reasoning errors, or violated constraints.\n"
                    "STRICT RULES: Do NOT copy the Gold Answer, do NOT write a full solution, and keep bullets short and style-neutral.\n\n"
                    f"<USER_PROMPT>\n{r['prompt']}\n</USER_PROMPT>\n\n"
                    f"<GOLD_ANSWER>\n{gold}\n</GOLD_ANSWER>\n\n"
                    f"<STUDENT_ANSWER>\n{y0}\n</STUDENT_ANSWER>"
                )
                c = call_fal(fal_key, args.frontier_model, [{"role": "user", "content": cp}], max_output_tokens=1024)
                critique = c["text"]
                ccost += c["cost"]
            return {"id": rid, "s0_passed": j0["passed"], "critique": critique, "cost": round(ccost, 6)}
        with cf.ThreadPoolExecutor(max_workers=6) as pool:
            for row in pool.map(run_crit, todo_crit):
                append_jsonl(crit_path, row)
                crit_map[row["id"]] = row
                total_cost += row["cost"]
        s0_pass = sum(v["s0_passed"] for v in crit_map.values())
        print(f"[probe30] s0_passed={s0_pass}/{len(probe)} (hard_needing_critique={len(probe)-s0_pass})", flush=True)

    # 3c. P-Direct: Student given full Gold Answer y* -> generate native CoT + answer
    dir_path = out_dir / "04_p_direct.jsonl"
    dir_map = load_jsonl_map(dir_path)
    todo_dir = [r for r in probe if str(r["id"]) not in dir_map]
    for i in range(0, len(todo_dir), args.batch_size):
        chunk = todo_dir[i : i + args.batch_size]
        msgs = []
        for r in chunk:
            gold = gold_map[str(r["id"])]["gold_answer"]
            p = (
                f"{r['prompt']}\n\n"
                "[Hidden Reference Answer for verification only — DO NOT mention or cite it in your thinking or answer; "
                "reason completely from scratch in your normal thorough way to arrive at an equally strong solution.]\n"
                f"{gold}"
            )
            msgs.append([{"role": "user", "content": p}])
        outs = stu.generate_batch(msgs, max_new_tokens=args.max_new_tokens)
        for r, o in zip(chunk, outs):
            row = {"id": str(r["id"]), **o}
            append_jsonl(dir_path, row)
            dir_map[row["id"]] = row
        print(f"[probe30] p_direct {len(dir_map)}/{len(probe)}", flush=True)

    # 3d. P-Critique: For failed items, student gets ONLY the 2-4 bullet critique -> solves from scratch
    pc_path = out_dir / "05_p_critique.jsonl"
    pc_map = load_jsonl_map(pc_path)
    todo_pc = [r for r in probe if str(r["id"]) not in pc_map]
    # Directly copy s0 for already-passed items; generate for failed items
    need_gen = []
    for r in todo_pc:
        rid = str(r["id"])
        if crit_map[rid]["s0_passed"]:
            row = {"id": rid, "from_s0": True, **{k: s0_map[rid][k] for k in ("reasoning", "answer", "output_tokens", "reasoning_tokens")}}
            append_jsonl(pc_path, row)
            pc_map[rid] = row
        else:
            need_gen.append(r)
    for i in range(0, len(need_gen), args.batch_size):
        chunk = need_gen[i : i + args.batch_size]
        msgs = []
        for r in chunk:
            crit = crit_map[str(r["id"])]["critique"]
            p = (
                f"{r['prompt']}\n\n"
                "[Key points to make sure you address thoroughly — act as if solving from scratch for the first time, "
                "and NEVER mention any hints, feedback, or previous attempts in your thinking or answer:]\n"
                f"{crit}"
            )
            msgs.append([{"role": "user", "content": p}])
        outs = stu.generate_batch(msgs, max_new_tokens=args.max_new_tokens)
        for r, o in zip(chunk, outs):
            row = {"id": str(r["id"]), "from_s0": False, **o}
            append_jsonl(pc_path, row)
            pc_map[row["id"]] = row
        print(f"[probe30] p_critique {len(pc_map)}/{len(probe)}", flush=True)

    # 4. Judge P-Direct & P-Critique vs Gold (catch-up rate on failed items!)
    j_path = out_dir / "06_final_judges.jsonl"
    j_map = load_jsonl_map(j_path)
    todo_j = [r for r in probe if str(r["id"]) not in j_map]
    if todo_j:
        def run_j(r):
            rid = str(r["id"])
            gold = gold_map[rid]["gold_answer"]
            jd = judge_vs_gold(fal_key, args.frontier_model, r["prompt"], dir_map[rid]["answer"], gold)
            if crit_map[rid]["s0_passed"]:
                jc = {"passed": True, "cost": 0.0}
            else:
                jc = judge_vs_gold(fal_key, args.frontier_model, r["prompt"], pc_map[rid]["answer"], gold)
            return {
                "id": rid,
                "s0_passed": crit_map[rid]["s0_passed"],
                "direct_passed": jd["passed"],
                "critique_passed": jc["passed"],
                "cost": round(jd["cost"] + jc["cost"], 6),
            }
        with cf.ThreadPoolExecutor(max_workers=6) as pool:
            for row in pool.map(run_j, todo_j):
                append_jsonl(j_path, row)
                j_map[row["id"]] = row
                total_cost += row["cost"]

    # 5. Compute UNCONDITIONED Forward Policy Gap NLL & Bridge Gain on Qwen3.5-9B Base
    metrics_rows = []
    for r in probe:
        rid = str(r["id"])
        pr = r["prompt"]
        gold = gold_map[rid]["gold_answer"]
        g_cot = gold_map[rid]["gpt_long_cot"]
        g_rtok = len(stu.tok(g_cot, add_special_tokens=False)["input_ids"])

        m_s0 = stu.score_trace(pr, s0_map[rid]["reasoning"], s0_map[rid]["answer"], gold)
        m_gpt = stu.score_trace(pr, g_cot, gold, gold)
        m_dir = stu.score_trace(pr, dir_map[rid]["reasoning"], dir_map[rid]["answer"], gold)
        m_crit = stu.score_trace(pr, pc_map[rid]["reasoning"], pc_map[rid]["answer"], gold)
        # Also score splice: P-Critique CoT + GPT Gold Answer (tests answer-gap hypothesis!)
        m_splice = stu.score_trace(pr, pc_map[rid]["reasoning"], gold, gold)

        metrics_rows.append({
            "id": rid,
            "s0_passed": j_map[rid]["s0_passed"],
            "direct_passed": j_map[rid]["direct_passed"],
            "critique_passed": j_map[rid]["critique_passed"],
            "s0": {**m_s0, "rtok": s0_map[rid]["reasoning_tokens"]},
            "p_gpt_long": {**m_gpt, "rtok": g_rtok},
            "p_direct": {**m_dir, "rtok": dir_map[rid]["reasoning_tokens"]},
            "p_critique": {**m_crit, "rtok": pc_map[rid]["reasoning_tokens"]},
            "p_critique_splice_gold": {**m_splice, "rtok": pc_map[rid]["reasoning_tokens"]},
        })

    def agg(key: str, subset=None):
        rs = subset if subset is not None else metrics_rows
        def mean_of(field):
            vals = [x[key][field] for x in rs if x[key][field] is not None]
            return round(statistics.mean(vals), 4) if vals else None
        return {
            "n": len(rs),
            "avg_cot_nll": mean_of("cot_nll"),
            "avg_full_nll": mean_of("full_nll"),
            "avg_bridge_gain": mean_of("bridge_gain"),
            "avg_rtok": round(statistics.mean(x[key]["rtok"] for x in rs), 1) if rs else 0,
            "leak_count": sum(1 for x in rs if x[key]["leaked"]),
        }

    hard = [x for x in metrics_rows if not x["s0_passed"]]
    summary = {
        "n_total": len(metrics_rows),
        "s0_pass_rate": round(sum(x["s0_passed"] for x in metrics_rows) / len(metrics_rows) * 100, 2),
        "n_hard_failed_s0": len(hard),
        "hard_catchup_direct_pct": round(sum(x["direct_passed"] for x in hard) / len(hard) * 100, 2) if hard else None,
        "hard_catchup_critique_pct": round(sum(x["critique_passed"] for x in hard) / len(hard) * 100, 2) if hard else None,
        "overall_pass_direct_pct": round(sum(x["direct_passed"] for x in metrics_rows) / len(metrics_rows) * 100, 2),
        "overall_pass_critique_pct": round(sum(x["critique_passed"] for x in metrics_rows) / len(metrics_rows) * 100, 2),
        "api_cost_usd_this_run": round(total_cost, 4),
        "methods_all": {k: agg(k) for k in ("s0", "p_gpt_long", "p_direct", "p_critique", "p_critique_splice_gold")},
        "methods_hard_only": {k: agg(k, hard) for k in ("s0", "p_gpt_long", "p_direct", "p_critique", "p_critique_splice_gold")},
    }
    (out_dir / "probe30_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    (out_dir / "probe30_per_item.json").write_text(json.dumps(metrics_rows, indent=2, ensure_ascii=False) + "\n")
    print("=== PROBE30_DONE ===", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
