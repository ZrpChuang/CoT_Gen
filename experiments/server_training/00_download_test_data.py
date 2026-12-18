#!/usr/bin/env python3
"""Download and SHA256-verify the 4 test datasets from DATASET_MANIFEST.json and build eval_100_manifest.json."""
import concurrent.futures as cf
import glob
import hashlib
import json
import os
from pathlib import Path
import random
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "test_data"


def fetch_one(item: dict) -> tuple[str, str]:
    dest = ROOT / item["destination"]
    url = item["url"]
    expected = item["sha256"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == expected:
        return ("cached", str(dest))
    last_err = ""
    for _ in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read()
            if hashlib.sha256(raw).hexdigest() != expected:
                last_err = "sha256_mismatch"
                continue
            dest.write_bytes(raw)
            return ("ok", str(dest))
        except Exception as e:
            last_err = repr(e)
    return ("err", f"{dest}: {last_err}")


def build_eval_100():
    rng = random.Random(20261218)
    ifeval_rows = [json.loads(l) for l in (DATA / "ifeval/instruction_following_eval/data/input_data.jsonl").read_text().split("\n") if l.strip()]
    ifeval_idx = sorted(rng.sample(range(len(ifeval_rows)), 100))
    ifeval_keys = [ifeval_rows[i]["key"] for i in ifeval_idx]

    mc_rows = [json.loads(l) for l in (DATA / "multi_challenge/data/benchmark_questions.jsonl").read_text().split("\n") if l.strip()]
    by_axis = {}
    for i, r in enumerate(mc_rows):
        by_axis.setdefault(r.get("AXIS") or "unknown", []).append(i)
    axes = sorted(by_axis.keys())
    alloc = {ax: max(1, round(100 * len(by_axis[ax]) / len(mc_rows))) for ax in axes}
    while sum(alloc.values()) > 100:
        alloc[max(axes, key=lambda a: alloc[a])] -= 1
    while sum(alloc.values()) < 100:
        alloc[min(axes, key=lambda a: alloc[a])] += 1
    mc_idx = sorted(i for ax in axes for i in rng.sample(by_axis[ax], alloc[ax]))
    mc_ids = [mc_rows[i]["QUESTION_ID"] for i in mc_idx]

    ah_rows = [json.loads(l) for l in (DATA / "arena_hard_v2/data/arena-hard-v2.0/question.jsonl").read_text().split("\n") if l.strip()]
    hard_idx = [i for i, r in enumerate(ah_rows) if r.get("category") == "hard_prompt"]
    ah_idx = sorted(rng.sample(hard_idx, 100))
    ah_uids = [ah_rows[i]["uid"] for i in ah_idx]

    manifest = {
        "seed": 20261218,
        "created": "2026-12-18",
        "ifeval": {"total": len(ifeval_rows), "sampled": len(ifeval_keys), "indices": ifeval_idx, "keys": ifeval_keys},
        "multi_challenge": {"total": len(mc_rows), "sampled": len(mc_ids), "axis_allocation": alloc, "indices": mc_idx, "question_ids": mc_ids},
        "arena_hard_v2_hard": {"total_all": len(ah_rows), "total_hard": len(hard_idx), "sampled": len(ah_uids), "indices": ah_idx, "uids": ah_uids},
        "eq_bench3": {"mode": "full_45_scenarios", "scenario_prompts_exists": (DATA / "eq_bench3/data/scenario_prompts.txt").exists()},
    }
    out = DATA / "eval_100_manifest.json"
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"Saved {out}")


def main():
    tasks = []
    for p in sorted(glob.glob(str(DATA / "*/DATASET_MANIFEST.json"))):
        tasks.extend(json.loads(Path(p).read_text())["files"])
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        res = list(pool.map(fetch_one, tasks))
    counts = {}
    fails = []
    for st, msg in res:
        counts[st] = counts.get(st, 0) + 1
        if st not in ("ok", "cached"):
            fails.append(msg)
    print("Download summary:", counts)
    if fails:
        for f in fails[:10]:
            print("FAIL:", f)
        raise SystemExit(1)
    build_eval_100()


if __name__ == "__main__":
    main()
