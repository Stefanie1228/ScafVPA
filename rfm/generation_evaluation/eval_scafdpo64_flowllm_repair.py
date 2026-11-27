"""Compute frozen ScafVPA V3 C01/dX01/dG01 for FlowLLM S0->S1."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import rfm.llm_sampling.scafdpo64_flowllm_common as common
from rfm.generation_evaluation.scafdpo64_metrics_contract import ensure_metric_context, load_contracts


os.environ["FLOWLLM_SCAF_METRIC_CODE"] = str(common.SCAF_ROOT)
# Skip the compatibility engine's historical 800-step implementation-manifest
# loader.  This wrapper injects the approved Diff_step500 contracts below.
os.environ["FLOWLLM_SCAF_METRIC_VARIANT"] = "flowdpo64_runtime"

import rfm.generation_evaluation.eval_flowllm_scafvpa_dpo_v3_64bin_repair as engine  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--round", choices=("round0", "fresh"), required=True)
    parser.add_argument("--rfm-checkpoint", type=Path, required=True)
    args = parser.parse_args()
    root = common.resolve_eval_root(args.eval_root, args.round)
    common.bind_rfm0_checkpoint(args.rfm_checkpoint, args.round)
    engine.DATA = root
    engine.S0 = root / "llm_initial_10000_niggli.pt"
    engine.S1 = root / "flowllm_refined_10000.pt"
    engine.OUT = root / "scafdpo64_flowllm_c01_metrics.csv"
    engine.SUM = root / "scafdpo64_flowllm_c01_summary.json"
    engine.SC = common.SCAF_ROOT
    engine.SCALER = common.SCALER_CONTRACT
    engine.PREF = common.PREFERENCE_CONTRACT
    # The compatibility engine contains an obsolete historical BASE default.
    # Bind it to this run's server-derived metric context even though the
    # overridden contracts() function below is the active path.
    _, metric_context = ensure_metric_context()
    engine.BASE = metric_context
    engine.RESULT_SCHEMA = f"scafdpo64_flowllm_{args.round}_c01_v2"
    engine.COMPARISON_TARGET = "ScafVPA 64-bin Origin D7 Diff_step500 reporting contract"
    engine.PASS_MARKER = "SCAFDPO64_FLOWLLM_C01=PASS"
    engine.contracts = load_contracts
    sys.argv = [sys.argv[0]]
    engine.main()


if __name__ == "__main__":
    main()
