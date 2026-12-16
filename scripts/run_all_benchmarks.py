"""[Owner: TV2] Run evaluate + benchmark for EVERY checkpoint in weights/, then merge results/tables/summary.csv.

    python scripts/run_all_benchmarks.py                       # everything: evaluate + fp32/fp16/onnx
    python scripts/run_all_benchmarks.py --only i3d r2plus     # only checkpoints whose name contains these strings
    python scripts/run_all_benchmarks.py --precisions fp32 --no_eval
    python scripts/run_all_benchmarks.py --summary_only        # only rebuild summary.csv from existing JSON

Finds weights/*_cls.pt and weights/*_mil.pt automatically; the config comes from the checkpoint itself (cfg at training time) so it
matches the trained model. If the checkpoint was trained on another machine (different data path) add `--set data.frames_root=...`.
Each benchmark runs in its own process (clean RAM/VRAM). Steps with existing results are skipped (use --force to re-run).
MIL results written by train_mil.py (source=features) are rescored end to end by evaluate.py and overwritten
(the old version is kept as <tag>_mil_features.json).
fp16 only runs with a GPU; onnx only runs when <onnx_dir>/<tag>_<mode>.onnx exists (exported by TV4's export_onnx.py).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.benchmark import bench_json_name  # noqa: E402
from src.summary import build_summary, keep_feature_result, needs_eval  # noqa: E402


def discover(weights_dir, only):
    import torch
    import yaml

    tmp = ROOT / "results" / "tmp_cfg"
    tmp.mkdir(parents=True, exist_ok=True)
    runs = []
    for p in sorted(Path(weights_dir).glob("*_cls.pt")) + sorted(Path(weights_dir).glob("*_mil.pt")):
        if only and not any(o in p.stem for o in only):
            continue
        state = torch.load(p, map_location="cpu", weights_only=False)
        mode = state["mode"]
        tag = p.stem[: -len(f"_{mode}")]
        cfg_path = tmp / f"{tag}_{mode}.yaml"
        cfg_path.write_text(yaml.safe_dump(json.loads(json.dumps(state["cfg"])), allow_unicode=True),
                            encoding="utf-8")
        runs.append({"tag": tag, "mode": mode, "ckpt": str(p), "cfg": str(cfg_path)})
    return runs


def run(cmd):
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=ROOT).returncode


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default="weights")
    ap.add_argument("--tables", default="results/tables")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--precisions", nargs="+", default=["fp32", "fp16", "onnx"], choices=["fp32", "fp16", "onnx"])
    ap.add_argument("--onnx_pattern", default="weights/onnx/{tag}_{mode}.onnx")
    ap.add_argument("--set", nargs="*", default=[], metavar="KHOA=GIA_TRI")
    ap.add_argument("--device")
    ap.add_argument("--no_eval", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--summary_only", action="store_true")
    args = ap.parse_args()

    tables = ROOT / args.tables
    failures = []
    if not args.summary_only:
        import torch

        has_gpu = (args.device or "").startswith("cuda") or (not args.device and torch.cuda.is_available())
        extra = (["--set", *args.set] if args.set else []) + (["--device", args.device] if args.device else [])
        runs = discover(ROOT / args.weights, args.only)
        if not runs:
            raise SystemExit(f"No *_cls.pt / *_mil.pt checkpoints in {args.weights}")
        print(f"{len(runs)} checkpoint: {[r['tag'] + '/' + r['mode'] for r in runs]}")
        for r in runs:
            base = ["--config", r["cfg"], "--ckpt", r["ckpt"], "--mode", r["mode"], "--tag", r["tag"]]
            if not args.no_eval and needs_eval(tables / f"{r['tag']}_{r['mode']}.json", args.force):
                keep_feature_result(tables, r["tag"]) if r["mode"] == "mil" else None
                if run([sys.executable, "-m", "src.evaluate", *base, *extra]):
                    failures.append(f"evaluate {r['tag']}/{r['mode']}")
            for prec in args.precisions:
                dev_kind = "cuda" if has_gpu else "cpu"
                if (tables / bench_json_name(r["tag"], r["mode"], prec, dev_kind)).exists() and not args.force:
                    continue
                cmd = [sys.executable, "-m", "src.benchmark", *base, "--precision", prec, *extra]
                if prec == "fp16" and not has_gpu:
                    print(f"skipping fp16 {r['tag']}/{r['mode']}: no GPU")
                    continue
                if prec == "onnx":
                    onnx = ROOT / args.onnx_pattern.format(tag=r["tag"], mode=r["mode"])
                    if not onnx.exists():
                        print(f"skipping onnx {r['tag']}/{r['mode']}: {onnx} not found")
                        continue
                    cmd += ["--onnx", str(onnx)]
                if run(cmd):
                    failures.append(f"benchmark {prec} {r['tag']}/{r['mode']}")

    rows = build_summary(tables, tables / "summary.csv")
    print(f"\nsummary.csv: {len(rows)} rows -> {tables / 'summary.csv'}")
    if failures:
        print("FAILED steps:", *failures, sep="\n  ")
        sys.exit(1)


if __name__ == "__main__":
    main()
