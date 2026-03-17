"""
End-to-end pipeline:
  1. Train TST + PatchTST on AppliancesEnergy (NILM regression)
  2. Export both to ONNX
  3. Upload to ST Edge AI Developer Cloud
  4. Benchmark on STM32MP25
  5. Print latency / memory report

Usage
-----
  # Credentials via env vars (recommended):
  ST_EDGE_AI_USER=you@example.com ST_EDGE_AI_PASSWORD=secret python run_pipeline.py

  # Or supply on the CLI:
  python run_pipeline.py --user you@example.com --password secret

  # Skip training if ONNX models already exist:
  python run_pipeline.py --skip-training

  # Benchmark only a single model:
  python run_pipeline.py --model TST
"""

import argparse
import os
import sys

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--user",          default=None,
                   help="ST Edge AI username (or set ST_EDGE_AI_USER)")
    p.add_argument("--password",      default=None,
                   help="ST Edge AI password (or set ST_EDGE_AI_PASSWORD)")
    p.add_argument("--model",         choices=["TST", "PatchTST", "both"],
                   default="both", help="Which model(s) to run (default: both)")
    p.add_argument("--skip-training", action="store_true",
                   help="Load existing ONNX files instead of re-training")
    p.add_argument("--onnx-dir",      default="onnx_models",
                   help="Directory containing / to store ONNX models")
    p.add_argument("--board",         default="STM32MP257F-EV1",
                   help="ST Edge AI target board identifier")
    p.add_argument("--quantize",      action="store_true",
                   help="Request INT8 post-training quantization on the cloud")
    p.add_argument("--dry-run",       action="store_true",
                   help="Skip cloud upload – only train and export")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    models_to_run = ["TST", "PatchTST"] if args.model == "both" else [args.model]

    # -----------------------------------------------------------------------
    # Step 1 & 2 – Train and export
    # -----------------------------------------------------------------------
    onnx_paths: dict[str, str] = {}

    if args.skip_training:
        for name in models_to_run:
            path = os.path.join(args.onnx_dir, f"{name}.onnx")
            if not os.path.exists(path):
                sys.exit(f"[ERROR] --skip-training set but {path} not found.")
            onnx_paths[name] = path
            print(f"  [skip-training] Using existing {path}")
    else:
        from train_export import load_appliances_energy, build_dataloaders
        from train_export import train_tst, train_patchtst, export_onnx, verify_onnx

        X, y, splits = load_appliances_energy()
        dls = build_dataloaders(X, y, splits)

        trainers = {"TST": train_tst, "PatchTST": train_patchtst}
        for name in models_to_run:
            learn = trainers[name](dls)
            path  = export_onnx(learn, name, out_dir=args.onnx_dir)
            verify_onnx(path, dls.vars, dls.len)
            onnx_paths[name] = path

    if args.dry_run:
        print("\n[dry-run] Stopping before cloud upload.")
        return

    # -----------------------------------------------------------------------
    # Step 3 & 4 – ST Edge AI upload + benchmark
    # -----------------------------------------------------------------------
    from st_edge_ai_client import STEdgeAIClient, print_benchmark_report

    client = STEdgeAIClient(username=args.user, password=args.password)

    all_results: dict[str, dict] = {}
    for name, path in onnx_paths.items():
        print(f"\n[pipeline] Running benchmark for {name} on {args.board} ...")
        results = client.run(
            onnx_path=path,
            board=args.board,
            quantize=args.quantize,
        )
        all_results[name] = results
        print_benchmark_report(name, results)

    # -----------------------------------------------------------------------
    # Step 5 – Side-by-side comparison
    # -----------------------------------------------------------------------
    if len(all_results) == 2:
        print("\n" + "="*60)
        print("  TST vs PatchTST on STM32MP25 – summary")
        print("="*60)
        header = f"  {'Metric':<28} {'TST':>12}  {'PatchTST':>12}"
        print(header)
        print("  " + "-"*56)
        for metric in ["latency_ms", "throughput_fps", "ram_kb", "flash_kb", "macc"]:
            vals = {}
            for n, r in all_results.items():
                v = r.get("inference", r).get(metric) or r.get(metric)
                vals[n] = str(v) if v is not None else "N/A"
            row = f"  {metric:<28} {vals.get('TST','N/A'):>12}  {vals.get('PatchTST','N/A'):>12}"
            print(row)
        print()


if __name__ == "__main__":
    main()
