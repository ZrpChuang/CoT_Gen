#!/usr/bin/env python3
"""Resumable teacher CoT rollout generator with strict anti-truncation filtering."""
import argparse
import concurrent.futures as cf
import json
import os
from pathlib import Path
import random
import threading
import time

import httpx

FAL_URL = "https://fal.run/openrouter/router/openai/v1/responses"
LOCK = threading.Lock()


def load_fal_key(key_path: Path) -> str:
    env_k = os.environ.get("FAL_KEY", "").strip()
    if env_k:
        return env_k
    if key_path.exists():
        return key_path.read_text().strip()
    raise RuntimeError(f"FAL key not found in FAL_KEY env or {key_path}")


def call_fal(fal_key: str, model: str, prompt: str, max_out: int) -> dict:
    payload = {"model": model, "input": [{"role": "user", "content": prompt}], "max_output_tokens": max_out}
    last_err = None
    for attempt in range(5):
        t0 = time.time()
        try:
            with httpx.Client(timeout=httpx.Timeout(300.0, connect=30.0)) as client:
                r = client.post(FAL_URL, headers={"Authorization": f"Key {fal_key}", "Content-Type": "application/json"}, json=payload)
            dt = time.time() - t0
            if r.status_code in (429, 500, 502, 503, 504):
                last_err = f"HTTP {r.status_code}"
                time.sleep(min(2 ** attempt * 3 + random.random() * 2, 45))
                continue
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:240]}")
            body = r.json()
            if body.get("error"):
                raise RuntimeError(str(body.get("error"))[:200])
            r_parts, a_parts = [], []
            for item in body.get("output", []):
                t = item.get("type")
                if t == "reasoning":
                    for s in item.get("summary", []) or []:
                        if isinstance(s, dict) and s.get("text"):
                            r_parts.append(s["text"])
                    for c in item.get("content", []) or []:
                        if isinstance(c, dict) and c.get("text"):
                            r_parts.append(c["text"])
                elif t == "message":
                    for c in item.get("content", []) or []:
                        if isinstance(c, dict) and c.get("text"):
                            a_parts.append(c["text"])
            return {
                "status": body.get("status"),
                "reasoning": "\n".join(r_parts).strip(),
                "answer": "\n".join(a_parts).strip(),
                "usage": body.get("usage") or {},
                "latency_s": round(dt, 2),
            }
        except Exception as e:
            last_err = f"{type(e).__name__}: {str(e)[:180]}"
            if attempt < 4:
                time.sleep(min(2 ** attempt * 3 + random.random() * 2, 45))
    raise RuntimeError(f"Failed after 5 attempts: {last_err}")


def call_intranet(base_url: str, model: str, prompt: str, max_out: int) -> dict:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_out, "temperature": 0.6}
    last_err = None
    for attempt in range(4):
        t0 = time.time()
        try:
            with httpx.Client(timeout=httpx.Timeout(300.0, connect=30.0)) as client:
                r = client.post(url, json=payload)
            dt = time.time() - t0
            if r.status_code in (429, 500, 502, 503, 504):
                last_err = f"HTTP {r.status_code}"
                time.sleep(min(2 ** attempt * 3, 30))
                continue
            r.raise_for_status()
            body = r.json()
            choice = body["choices"][0]
            msg = choice["message"]
            reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
            answer = (msg.get("content") or "").strip()
            if not reasoning and "<think>" in answer and "</think>" in answer:
                pre, post = answer.split("</think>", 1)
                reasoning = pre.replace("<think>", "", 1).strip()
                answer = post.strip()
            status = "completed" if choice.get("finish_reason") == "stop" else str(choice.get("finish_reason"))
            return {"status": status, "reasoning": reasoning, "answer": answer, "usage": body.get("usage") or {}, "latency_s": round(dt, 2)}
        except Exception as e:
            last_err = f"{type(e).__name__}: {str(e)[:180]}"
            if attempt < 3:
                time.sleep(min(2 ** attempt * 3, 30))
    raise RuntimeError(f"Intranet call failed: {last_err}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["fal", "intranet"], default="fal")
    ap.add_argument("--model", default="qwen/qwen3.5-397b-a17b")
    ap.add_argument("--intranet-url", default="http://172.31.40.11:30000/v1")
    ap.add_argument("--fal-key-file", default=str(Path.home() / ".config/cot_gen/fal.key"))
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--max-out", type=int, default=16384)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "rollout_raw.jsonl"
    sft_path = out_dir / "sft_train.jsonl"
    stats_path = out_dir / "rollout_stats.json"

    prompts = [json.loads(l) for l in Path(args.prompts).read_text().split("\n") if l.strip()][: args.limit]
    existing = {}
    if raw_path.exists():
        for l in raw_path.read_text().split("\n"):
            if l.strip():
                r = json.loads(l)
                existing[str(r["id"])] = r
    pending = [p for p in prompts if str(p["id"]) not in existing]
    print(f"[rollout] provider={args.provider} model={args.model} total={len(prompts)} existing={len(existing)} pending={len(pending)}", flush=True)

    fal_key = load_fal_key(Path(args.fal_key_file)) if args.provider == "fal" else ""
    errors = 0

    def run_one(item):
        if args.provider == "fal":
            res = call_fal(fal_key, args.model, item["prompt"], args.max_out)
        else:
            res = call_intranet(args.intranet_url, args.model, item["prompt"], args.max_out)
        return {"id": str(item["id"]), "language": item.get("language", ""), "prompt": item["prompt"], "teacher_model": args.model, **res}

    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_one, it): it for it in pending}
        for f in cf.as_completed(futs):
            it = futs[f]
            try:
                row = f.result()
                with LOCK:
                    with raw_path.open("a") as fh:
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                        fh.flush()
                    existing[row["id"]] = row
            except Exception as e:
                errors += 1
                if errors <= 10:
                    print(f"  ERROR id={it['id']}: {e}", flush=True)
            done = len(existing) + errors
            if done % 50 == 0 or done == len(prompts):
                print(f"[rollout] {len(existing)}/{len(prompts)} ok, {errors} err", flush=True)

    # Filter clean completed samples into sft_train.jsonl
    kept = []
    tot_cost = 0.0
    tot_out = tot_reason = incomplete = 0
    for item in prompts:
        r = existing.get(str(item["id"]))
        if not r:
            continue
        u = r.get("usage") or {}
        tot_cost += float(u.get("cost") or 0.0)
        tot_out += u.get("output_tokens", u.get("completion_tokens", 0))
        tot_reason += (u.get("output_tokens_details") or {}).get("reasoning_tokens", 0)
        if r.get("status") != "completed" or not r.get("answer") or not r.get("reasoning"):
            incomplete += 1
            continue
        kept.append({"id": r["id"], "prompt": r["prompt"], "reasoning": r["reasoning"], "answer": r["answer"], "teacher_model": args.model})

    with sft_path.open("w") as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats = {
        "provider": args.provider,
        "model": args.model,
        "requested": len(prompts),
        "raw_collected": len(existing),
        "errors": errors,
        "dropped_incomplete_or_empty": incomplete,
        "kept_for_sft": len(kept),
        "total_output_tokens": tot_out,
        "total_reasoning_tokens": tot_reason,
        "exact_fal_cost_usd": round(tot_cost, 4),
    }
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n")
    print("=== ROLLOUT_DONE ===", json.dumps(stats, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
