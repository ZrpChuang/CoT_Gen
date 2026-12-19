#!/usr/bin/env python3
"""Evaluate local Qwen3.5-9B + LoRA adapter (no merged weights!) on eval_100 and write conclusion markdown."""
import argparse
import concurrent.futures as cf
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import sys
import threading
import time

import httpx
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "test_data"
FAL_URL = "https://fal.run/openrouter/router/openai/v1/responses"
LOCK = threading.Lock()


def load_fal_key(key_path: Path) -> str:
    return os.environ.get("FAL_KEY", "").strip() or key_path.read_text().strip()


def call_fal_judge(fal_key: str, model: str, messages: list[dict]) -> dict:
    payload = {"model": model, "input": messages, "max_output_tokens": 4096}
    last_err = None
    for attempt in range(5):
        try:
            with httpx.Client(timeout=httpx.Timeout(180.0, connect=30.0)) as client:
                r = client.post(FAL_URL, headers={"Authorization": f"Key {fal_key}", "Content-Type": "application/json"}, json=payload)
            if r.status_code in (429, 500, 502, 503, 504):
                last_err = f"HTTP {r.status_code}"
                time.sleep(min(2 ** attempt * 3, 30))
                continue
            r.raise_for_status()
            body = r.json()
            ans = "\n".join(c.get("text", "") for item in body.get("output", []) if item.get("type") == "message" for c in (item.get("content") or []) if isinstance(c, dict))
            return {"answer": ans, "usage": body.get("usage") or {}}
        except Exception as e:
            last_err = repr(e)
            time.sleep(min(2 ** attempt * 3, 30))
    raise RuntimeError(f"Judge failed: {last_err}")


def split_think(text: str) -> tuple[str, str]:
    if "</think>" in text:
        pre, post = text.split("</think>", 1)
        return pre.replace("<think>", "", 1).strip(), post.strip()
    return "", text.strip()


class LocalLoRAGenerator:
    def __init__(self, base_dir: str, lora_dir: str | None):
        self.tokenizer = AutoTokenizer.from_pretrained(base_dir, trust_remote_code=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        model = AutoModelForCausalLM.from_pretrained(
            base_dir, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0}, trust_remote_code=True
        )
        if lora_dir:
            model = PeftModel.from_pretrained(model, lora_dir)
        model.eval()
        self.model = model

    @torch.inference_mode()
    def generate_batch(self, batch_messages: list[list[dict]], max_new_tokens: int = 8192, temperature: float = 0.6) -> list[dict]:
        prompt_strs = [self.tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in batch_messages]
        inputs = self.tokenizer(prompt_strs, return_tensors="pt", padding=True).to(self.model.device)
        in_len = inputs["input_ids"].shape[1]
        out_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0),
            temperature=temperature if temperature > 0 else None,
            top_p=0.95 if temperature > 0 else None,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        results = []
        eos_id = self.tokenizer.eos_token_id
        pad_id = self.tokenizer.pad_token_id
        for row_ids in out_ids:
            gen_ids = row_ids[in_len:]
            # Trim trailing pad/eos tokens for accurate token count
            valid = gen_ids.tolist()
            while valid and valid[-1] in (eos_id, pad_id):
                valid.pop()
            raw = self.tokenizer.decode(valid, skip_special_tokens=True)
            reasoning, answer = split_think(raw)
            r_tok = len(self.tokenizer(reasoning, add_special_tokens=False)["input_ids"]) if reasoning else 0
            results.append({"answer": answer, "reasoning": reasoning, "output_tokens": len(valid), "reasoning_tokens": r_tok})
        return results

    @torch.inference_mode()
    def generate(self, messages: list[dict], max_new_tokens: int = 8192, temperature: float = 0.6) -> dict:
        return self.generate_batch([messages], max_new_tokens=max_new_tokens, temperature=temperature)[0]


def load_questions(bench: str, manifest: dict) -> list[dict]:
    if bench == "ifeval":
        rows = [dict(json.loads(l), id=str(json.loads(l)["key"])) for l in (DATA / "ifeval/instruction_following_eval/data/input_data.jsonl").read_text().split("\n") if l.strip()]
        keep = {str(k) for k in manifest["ifeval"]["keys"]}
        return [r for r in rows if r["id"] in keep]
    if bench == "multi_challenge":
        rows = [dict(json.loads(l), id=str(json.loads(l)["QUESTION_ID"])) for l in (DATA / "multi_challenge/data/benchmark_questions.jsonl").read_text().split("\n") if l.strip()]
        keep = {str(k) for k in manifest["multi_challenge"]["question_ids"]}
        return [r for r in rows if r["id"] in keep]
    if bench == "arena_hard_v2":
        rows = [dict(json.loads(l), id=str(json.loads(l)["uid"])) for l in (DATA / "arena_hard_v2/data/arena-hard-v2.0/question.jsonl").read_text().split("\n") if l.strip()]
        keep = {str(k) for k in manifest["arena_hard_v2_hard"]["uids"]}
        return [r for r in rows if r["id"] in keep]
    text = (DATA / "eq_bench3/data/scenario_prompts.txt").read_text()
    res = []
    for m in re.finditer(r"^########[ \t]*(\S+)[^\n]*\n(.*?)(?=^########\s|\Z)", text, re.M | re.S):
        ps = [p.strip() for p in re.split(r"^#######\s*Prompt\d+[^\n]*\n", m[2], flags=re.M)[1:] if p.strip()]
        if ps:
            res.append({"id": m[1], "prompts": ps})
    return res


def ci_mean(values, scale=100):
    n = len(values)
    mean = statistics.mean(values)
    if all(x in (0, 1) for x in values):
        z = 1.95996398454
        den = 1 + z * z / n
        mid = (mean + z * z / (2 * n)) / den
        rad = z * math.sqrt(mean * (1 - mean) / n + z * z / (4 * n * n)) / den
        lo, hi = mid - rad, mid + rad
    else:
        rad = 1.96 * statistics.stdev(values) / math.sqrt(n) if n > 1 else 0
        lo, hi = max(0, mean - rad), min(1, mean + rad)
    return {"score": round(mean * scale, 2), "ci95": [round(lo * scale, 2), round(hi * scale, 2)], "n": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--base-dir", default=str(Path.home() / "tmp_cache/models/Qwen3.5-9B"))
    ap.add_argument("--lora-dir", default="")
    ap.add_argument("--judge", default="openai/gpt-6.2-sol")
    ap.add_argument("--fal-key-file", default=str(Path.home() / ".config/cot_gen/fal.key"))
    ap.add_argument("--max-new-tokens", type=int, default=8192)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--benches", nargs="+", default=["ifeval", "multi_challenge", "arena_hard_v2"])
    ap.add_argument("--work-dir", required=True)
    args = ap.parse_args()

    manifest = json.loads((DATA / "eval_100_manifest.json").read_text())
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    results_dir = ROOT / "experiments/server_training/results" / args.run_name
    results_dir.mkdir(parents=True, exist_ok=True)

    gen = LocalLoRAGenerator(args.base_dir, args.lora_dir or None)
    fal_key = load_fal_key(Path(args.fal_key_file)) if any(b != "ifeval" for b in args.benches) else ""

    summary = {"run_name": args.run_name, "base_dir": args.base_dir, "lora_dir": args.lora_dir, "judge": args.judge, "benches": {}}

    for bench in args.benches:
        bdir = work_dir / bench
        bdir.mkdir(parents=True, exist_ok=True)
        qs = load_questions(bench, manifest)
        rpath = bdir / "responses.jsonl"
        existing = {}
        if rpath.exists():
            for l in rpath.read_text().split("\n"):
                if l.strip():
                    r = json.loads(l)
                    existing[str(r["id"])] = r
        print(f"[{bench}] generating: existing={len(existing)} total={len(qs)} batch_size={args.batch_size}", flush=True)
        todo = [q for q in qs if str(q["id"]) not in existing]
        for start in range(0, len(todo), args.batch_size):
            chunk = todo[start : start + args.batch_size]
            batch_msgs = [q["CONVERSATION"] if bench == "multi_challenge" else [{"role": "user", "content": q["prompt"]}] for q in chunk]
            outs = gen.generate_batch(batch_msgs, max_new_tokens=args.max_new_tokens)
            with rpath.open("a") as f:
                for q, out in zip(chunk, outs):
                    row = {"id": str(q["id"]), **out}
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    existing[str(q["id"])] = row
            print(f"[{bench}] gen {len(existing)}/{len(qs)}", flush=True)

        avg_r_tok = round(statistics.mean(existing[str(q["id"])]["reasoning_tokens"] for q in qs), 1)
        avg_out_tok = round(statistics.mean(existing[str(q["id"])]["output_tokens"] for q in qs), 1)

        if bench == "ifeval":
            sys.path.insert(0, str(DATA / "ifeval"))
            from instruction_following_eval import evaluation_lib as E
            from langdetect import DetectorFactory
            DetectorFactory.seed = 0
            strict, loose = [], []
            for q in qs:
                inp = E.InputExample(**{k: v for k, v in q.items() if k != "id"})
                mp = {q["prompt"]: existing[str(q["id"])]["answer"]}
                strict.append(int(E.test_instruction_following_strict(inp, mp).follow_all_instructions))
                loose.append(int(E.test_instruction_following_loose(inp, mp).follow_all_instructions))
            m = {"prompt_strict": ci_mean(strict), "prompt_loose": ci_mean(loose)}
        elif bench == "multi_challenge":
            def j_mc(q):
                ans = existing[str(q["id"])]["answer"]
                p = f'You are tasked with evaluating a model response to see if it meets a specific criteria.\nThe criteria will always be YES/NO evaluation.\n\nThe model response is as follows:\n<MODEL_RESPONSE>\n{ans}\n</MODEL_RESPONSE>\n\nThe criteria that the model response must meet is as follows. Be VERY STRICT!:\n<CRITERIA>\n{q["TARGET_QUESTION"]}\n</CRITERIA>\n\nPrint your reasoning followed by your verdict, either "YES" or "NO".'
                out = call_fal_judge(fal_key, args.judge, [{"role": "user", "content": p}])
                ms = re.findall(r"\b(YES|NO)\b", out["answer"].upper())
                return {"id": str(q["id"]), "axis": q["AXIS"], "passed": bool(ms and ms[-1] == q["PASS_CRITERIA"])}
            with cf.ThreadPoolExecutor(max_workers=12) as pool:
                js = list(pool.map(j_mc, qs))
            m = {"overall": ci_mean([int(x["passed"]) for x in js])}
        elif bench == "arena_hard_v2":
            spec = importlib.util.spec_from_file_location("arena_jp", DATA / "arena_hard_v2/utils/judge_utils.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            settings = mod.JUDGE_SETTINGS["hard_prompt"]
            bp = DATA / "arena_hard_v2/data/arena-hard-v2.0/model_answer" / (settings["baseline"] + ".jsonl")
            baselines = {str(r["uid"]): r["messages"][-1]["content"]["answer"] for r in (json.loads(l) for l in bp.read_text().split("\n") if l.strip())}
            values = {"A>B": (1, 1), "A>>B": (1, 3), "A=B": (0.5, 1), "B=A": (0.5, 1), "A<B": (0, 1), "A<<B": (0, 3), "B>A": (0, 1), "B>>A": (0, 3), "B<A": (1, 1), "B<<A": (1, 3)}
            def j_ah(q):
                cand, base_a = existing[str(q["id"])]["answer"], baselines[str(q["id"])]
                games = []
                for i, (a, b) in enumerate(((base_a, cand), (cand, base_a))):
                    u = f"<|User Prompt|>\n{q['prompt']}\n\n<|The Start of Assistant A's Answer|>\n{a}\n<|The End of Assistant A's Answer|>\n\n<|The Start of Assistant B's Answer|>\n{b}\n<|The End of Assistant B's Answer|>"
                    out = call_fal_judge(fal_key, args.judge, [{"role": "system", "content": settings["system_prompt"]}, {"role": "user", "content": u}])
                    ls = re.findall(r"\[\[([AB<>=]+)\]\]", out["answer"].upper()) or re.findall(r"\[([AB<>=]+)\]", out["answer"].upper())
                    v, w = values.get(ls[-1], (0.5, 1)) if ls else (0.5, 1)
                    games.append({"candidate_score": v if i else 1 - v, "weight": w})
                return {"id": str(q["id"]), "games": games}
            with cf.ThreadPoolExecutor(max_workers=12) as pool:
                js = list(pool.map(j_ah, qs))
            num = sum(g["candidate_score"] * g["weight"] for x in js for g in x["games"])
            den = sum(g["weight"] for x in js for g in x["games"])
            m = {"hard_prompt": {"score": round(num / den * 100, 2), "n": len(js)}}

        summary["benches"][bench] = {"metrics": m, "avg_reasoning_tokens": avg_r_tok, "avg_output_tokens": avg_out_tok}
        print(f"=== EVAL_DONE {bench}: {json.dumps(m)} | avg_reason_tok={avg_r_tok} ===", flush=True)

    (results_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    # Write conclusion markdown
    md_path = ROOT / f"docs/conclusions/{args.run_name}_eval100.md"
    lines = [f"# 服务器训练验收结果：`{args.run_name}`", "", f"- **基座**：`Qwen/Qwen3.5-9B`", f"- **裁判**：`{args.judge}`", "", "| Benchmark | 得分 | 平均思考 Token | 平均输出 Token |", "|---|---:|---:|---:|"]
    for b, v in summary["benches"].items():
        m = v["metrics"]
        sc = m.get("prompt_strict", m.get("overall", m.get("hard_prompt", {}))).get("score", "—")
        lines.append(f"| {b} | **{sc}** | {v['avg_reasoning_tokens']} | {v['avg_output_tokens']} |")
    md_path.write_text("\n".join(lines) + "\n")
    print(f"Wrote {results_dir / 'metrics.json'} and {md_path}", flush=True)


if __name__ == "__main__":
    main()
