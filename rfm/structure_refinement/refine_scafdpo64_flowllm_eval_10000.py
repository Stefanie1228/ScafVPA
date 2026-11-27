"""Run the frozen FlowLLM RFM sampler on ScafDPO64 S0 structures."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
from pathlib import Path

import rfm.llm_sampling.scafdpo64_flowllm_common as common


RFM_BATCH_SIZE = 512


def resolve_checkpoint(explicit: Path | None) -> Path:
    if explicit is not None:
        checkpoint = explicit
    else:
        run_root = Path(
            os.environ.get("SCAFDPO64_RFM_RUN_ROOT", "/yourpath")
        )
        matches = sorted(run_root.glob("**/checkpoints/epoch=19-*.ckpt"))
        if len(matches) != 1:
            raise RuntimeError(
                f"expected exactly one epoch-19 checkpoint below {run_root}, found {len(matches)}: {matches}"
            )
        checkpoint = matches[0]
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    return checkpoint.resolve()


def pin_refinement_contract(
    eval_root: Path,
    checkpoint: Path,
    baseline: object,
    batch_size: int,
) -> None:
    source_root = Path("/yourpath")
    architecture = Path("/yourpath") / 'rfm/flow_network/arch.py'
    numerics = Path("/yourpath") / 'rfm/structure_refinement/flowllm_rfm_numerics.py'
    path = eval_root / "rfm_refinement_run_contract_v2.json"
    contract = {
        "schema": "scafdpo64_rfm_refinement_run_contract_v2",
        "input_cache_sha256": common.sha256_file(baseline.CACHE),
        "checkpoint_sha256": common.sha256_file(checkpoint),
        "inference": {
            "num_steps": 250,
            "method": "euler",
            "anti_anneal": 5.0,
            "anneal_coords": True,
            "anneal_types": False,
            "anneal_lattice": False,
            "batch_size": int(batch_size),
            "zero_distance_direction_policy": (
                "torch.nn.functional.normalize(eps=1e-12); "
                "zero edge maps to zero direction"
            ),
        },
        "implementation_sha256": {
            "wrapper": common.sha256_file(Path(__file__).resolve()),
            "baseline_refiner": common.sha256_file(Path(baseline.__file__).resolve()),
            "rfm_architecture": common.sha256_file(architecture),
            "rfm_numerics": common.sha256_file(numerics),
        },
    }
    if path.is_file():
        if json.loads(path.read_text(encoding="utf-8")) != contract:
            raise RuntimeError("RFM refinement resume contract mismatch")
        return
    if baseline.DB.is_file():
        connection = sqlite3.connect(baseline.DB)
        try:
            count = int(connection.execute("SELECT COUNT(*) FROM refined").fetchone()[0])
        finally:
            connection.close()
        if count:
            raise RuntimeError(
                "existing RFM refinement rows have no frozen run contract; use a new run root"
            )
    common.json_dump_atomic(path, contract)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--eval-root", type=Path)
    parser.add_argument("--round", choices=("round0", "fresh"), required=True)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--batch-size", type=int, default=RFM_BATCH_SIZE)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    eval_root = common.resolve_eval_root((args.eval_root or Path(
        os.environ.get(
            "SCAFDPO64_EVAL_ROOT",
            "/yourpath",
        )
    )), args.round)
    checkpoint = resolve_checkpoint(args.checkpoint)
    common.bind_rfm0_checkpoint(checkpoint, args.round)
    import rfm.structure_refinement.refine_flowllm_7b_eval_10000 as baseline

    baseline.DATA = eval_root
    baseline.CACHE = eval_root / "llm_initial_10000_niggli.pt"
    baseline.CKPT = checkpoint
    baseline.DB = eval_root / "rfm_refined_10000.sqlite"
    baseline.CSV = eval_root / "flowllm_refined_10000.csv"
    baseline.PT = eval_root / "flowllm_refined_10000.pt"
    baseline.BATCH_SIZE = int(args.batch_size)

    if (baseline.NUM_STEPS, baseline.ANTI_ANNEAL) != (250, 5.0):
        raise RuntimeError("frozen RFM inference settings changed unexpectedly")
    if not baseline.CACHE.is_file():
        raise FileNotFoundError(baseline.CACHE)
    pin_refinement_contract(eval_root, checkpoint, baseline, args.batch_size)
    print(f"RFM_CHECKPOINT={checkpoint}", flush=True)
    if args.preflight:
        baseline.preflight()
    else:
        baseline.run()


if __name__ == "__main__":
    main()
