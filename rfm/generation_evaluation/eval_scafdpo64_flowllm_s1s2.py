"""Run exact CHGNet-500 and compute frozen ScafVPA V3 C12 metrics."""

from __future__ import annotations

import json
import argparse
import os
import sys
from pathlib import Path

import rfm.llm_sampling.scafdpo64_flowllm_common as common
from rfm.generation_evaluation.scafdpo64_metrics_contract import ensure_metric_context, load_contracts


os.environ["FLOWLLM_SCAF_METRIC_CODE"] = str(common.SCAF_ROOT)
# Skip the compatibility engine's historical 800-step implementation-manifest
# loader.  load_s1s2_contracts() supplies the approved Diff_step500 lineage.
os.environ["FLOWLLM_SCAF_METRIC_VARIANT"] = "flowdpo64_runtime"

import rfm.generation_evaluation.eval_flowllm_scafvpa_dpo_v3_64bin_s1s2 as engine  # noqa: E402


def load_s1s2_contracts():
    contracts = load_contracts()
    expected = {
        "model_version": "0.3.0",
        "optimizer": "FIRE",
        "cell_filter": "FrechetCellFilter",
        "relax_cell": True,
        "fmax_eV_per_A": 0.1,
        "steps": 500,
        "on_isolated_atoms": "error",
    }
    if dict(engine.DEFAULT_RELAX_CONFIG) != expected:
        raise RuntimeError(f"CHGNet contract drift: {engine.DEFAULT_RELAX_CONFIG}")
    return contracts


def _is_formal_command(arguments: list[str]) -> bool:
    marker = 'rfm/generation_evaluation/eval_scafdpo64_flowllm_s1s2.py'
    return "--run" in arguments and any(Path(argument).name == marker for argument in arguments)


def assert_no_duplicate_formal_job() -> None:
    duplicates = []
    for child in Path("/proc").iterdir():
        if not child.name.isdigit() or int(child.name) == os.getpid():
            continue
        try:
            arguments = [
                value.decode(errors="replace")
                for value in (child / "cmdline").read_bytes().split(b"\x00")
                if value
            ]
        except Exception:
            continue
        if _is_formal_command(arguments):
            duplicates.append((int(child.name), arguments))
    if duplicates:
        raise RuntimeError(f"formal ScafDPO64 S1->S2 job already running: {duplicates}")
    print("NO_DUPLICATE_FORMAL_JOB=PASS", flush=True)


def pin_s1s2_contract(
    root: Path,
    output: Path,
    *,
    round_name: str,
    rfm_checkpoint: Path,
) -> None:
    s1_path = root / "flowllm_refined_10000.pt"
    if not s1_path.is_file():
        raise FileNotFoundError(s1_path)
    _, context_path = ensure_metric_context()
    contract_path = output / "scafdpo64_s1s2_run_contract.json"
    contract = {
        "schema": "scafdpo64_s1s2_run_contract_v1",
        "s1_sha256": common.sha256_file(s1_path),
        "round": round_name,
        "rfm0_checkpoint": common.bind_rfm0_checkpoint(rfm_checkpoint, round_name),
        "scaler_sha256": common.sha256_file(common.SCALER_CONTRACT),
        "preference_sha256": common.sha256_file(common.PREFERENCE_CONTRACT),
        "metric_context_sha256": common.sha256_file(context_path),
        "chgnet_config": dict(engine.DEFAULT_RELAX_CONFIG),
        "chgnet_weight_sha256": engine.CHGNET_WEIGHT_SHA256,
        "implementation_sha256": {
            "wrapper": common.sha256_file(Path(__file__).resolve()),
            "engine": common.sha256_file(Path(engine.__file__).resolve()),
            "chgnet": common.sha256_file(Path("/yourpath") / 'shared/physical_relaxation/dpo_chgnet_relax.py'),
            "metrics": common.sha256_file(Path("/yourpath") / 'shared/repair_metrics/dpo_v2_metrics.py'),
        },
    }
    if contract_path.is_file():
        if json.loads(contract_path.read_text(encoding="utf-8")) != contract:
            raise RuntimeError("S1->S2 resume contract mismatch")
        return
    work = output / "chgnet_exact_scafvpa_contract" / "work"
    if work.exists() and any(work.glob("*.json")):
        raise RuntimeError(
            "existing CHGNet work has no frozen S1->S2 run contract; use a new run root"
        )
    common.json_dump_atomic(contract_path, contract)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--round", choices=("round0", "fresh"), required=True)
    parser.add_argument("--rfm-checkpoint", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    root = common.resolve_eval_root(args.eval_root, args.round)
    output = root / "scafdpo64_flowllm_s1s2"
    engine.DATA = root
    engine.S1_PT = root / "flowllm_refined_10000.pt"
    engine.SCAF_CODE = common.SCAF_ROOT
    engine.SCALER = common.SCALER_CONTRACT
    engine.PREFERENCE = common.PREFERENCE_CONTRACT
    _, metric_context = ensure_metric_context()
    engine.SCAF_RUN = common.SCALER_CONTRACT.parent.parent
    engine.BASE = metric_context
    engine.OUT_ROOT = output
    engine.CHGNET_DIR = output / "chgnet_exact_scafvpa_contract"
    engine.MANIFEST = output / "scafdpo64_s1_manifest.jsonl"
    engine.PER_SAMPLE = output / "scafdpo64_s1s2_metrics.csv"
    engine.SUMMARY = output / "scafdpo64_s1s2_summary.json"
    engine.PREFLIGHT_JSON = output / "preflight.json"
    engine.EXPERIMENT_LABEL = f"flowdpo64_{args.round}"
    engine.RESULT_SCHEMA = f"scafdpo64_flowllm_{args.round}_s1s2_v2"
    engine.COMPARISON_TARGET = "ScafVPA 64-bin Origin D7 Diff_step500 reporting contract"
    engine.PASS_MARKER = "SCAFDPO64_FLOWLLM_S1S2=PASS"
    engine.load_contracts = load_s1s2_contracts
    engine.assert_no_duplicate_formal_job = assert_no_duplicate_formal_job
    engine.release_only_known_holder = lambda: print(
        "GPU_HOLDER_AUTO_RELEASE=DISABLED; selected GPU must already be free", flush=True
    )
    output.mkdir(parents=True, exist_ok=True)
    pin_s1s2_contract(
        root,
        output,
        round_name=args.round,
        rfm_checkpoint=args.rfm_checkpoint,
    )
    if args.run:
        assert_no_duplicate_formal_job()
    sys.argv = [sys.argv[0], "--run" if args.run else "--preflight"]
    engine.main()


if __name__ == "__main__":
    main()
