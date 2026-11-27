"""Finalize S1 validity/COV and exact S2 novelty/proxy-SUN/MSUN metrics."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

import rfm.llm_sampling.scafdpo64_flowllm_common as common
import rfm.generation_evaluation.scafdpo64_benchmark_kernels as benchmark_kernels
from rfm.generation_evaluation.scafdpo64_metrics_contract import FLOW_MP20_TEST, HULL, audit_cov_test_reference, ensure_hull_lock, ensure_mp20_index, load_contracts


EXPECTED = 10_000
FULLTRAIN_BENCHMARK = Path('/yourpath') / 'shared/generation_evaluation/dpo_v3_benchmark_metrics.py'
# Round0 and Fresh use the same existing FlowLLM MP20 benchmark population.
MP20_TEST = FLOW_MP20_TEST


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def structure_from_s1(row: dict[str, Any]) -> Any:
    from pymatgen.core import Element, Lattice, Structure

    numbers = np.asarray(row["atomic_numbers"], dtype=np.int64)
    frac = np.asarray(row["frac_coords"], dtype=np.float64)
    lattice = np.asarray(row["lattice"], dtype=np.float64)
    if frac.shape != (len(numbers), 3) or lattice.shape != (3, 3):
        raise ValueError("invalid S1 array shape")
    return Structure(
        Lattice(lattice),
        [Element.from_Z(int(value)).symbol for value in numbers],
        frac,
        coords_are_cartesian=False,
        to_unit_cell=True,
    )


def load_benchmark_module() -> Any:
    if not FULLTRAIN_BENCHMARK.is_file():
        raise FileNotFoundError(FULLTRAIN_BENCHMARK)
    specification = importlib.util.spec_from_file_location(
        "scafdpo64_frozen_benchmark_metrics", FULLTRAIN_BENCHMARK
    )
    if specification is None or specification.loader is None:
        raise RuntimeError("cannot load frozen benchmark module")
    module = importlib.util.module_from_spec(specification)
    sys.modules[specification.name] = module
    specification.loader.exec_module(module)
    if (module.EXPECTED_GENERATED_COUNT, module.COV_STRUCTURE_CUTOFF, module.COV_COMPOSITION_CUTOFF) != (
        EXPECTED,
        0.4,
        10.0,
    ):
        raise RuntimeError("frozen benchmark constants changed")
    return module


def combined_s1_validity(rows: list[dict[str, Any]]) -> dict[str, Any]:
    from pymatgen.core import Structure

    count = 0
    for row in rows:
        try:
            structure = Structure.from_dict(row["s1_structure"])
            atomic_numbers = [int(site.specie.Z) for site in structure]
            unique = sorted(set(atomic_numbers))
            amounts = [atomic_numbers.count(value) for value in unique]
            count += bool(benchmark_kernels.structure_validity(structure, cutoff=0.5)) and bool(
                benchmark_kernels.smact_validity(unique, amounts)
            )
        except Exception:
            continue
    return {
        "valid_count": int(count),
        "valid_rate": float(count / EXPECTED),
        "definition": "structure_validity(cutoff=0.5 A) AND smact_validity",
    }


def strict_csv_bool(value: Any, *, field: str) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"true", "1"}:
        return True
    if text in {"false", "0"}:
        return False
    raise ValueError(f"{field} is not a strict boolean: {value!r}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--round", choices=("round0", "fresh"), required=True)
    parser.add_argument("--rfm-checkpoint", type=Path, required=True)
    args = parser.parse_args()
    common.bind_rfm0_checkpoint(args.rfm_checkpoint, args.round)
    if str(common.SCAF_ROOT) not in sys.path:
        sys.path.insert(0, str(common.SCAF_ROOT))
    from shared.runtime_support.dpo_candidate_io import read_json, read_jsonl
    from shared.physical_relaxation.dpo_chgnet_relax import CHGNET_WEIGHT_SHA256
    from shared.repair_metrics.dpo_v2_contracts import load_verified_phase_diagram
    from shared.rtmp_preference_mining.dpo_v2_evaluation import mixed_proxy_v2, novelty_against_mp20_v2

    _, _, _, metric_implementation = load_contracts()
    mp20_index, mp20_index_audit = ensure_mp20_index()
    hull_lock, _ = ensure_hull_lock()
    benchmark = load_benchmark_module()
    cov_reference = audit_cov_test_reference()
    root = common.resolve_eval_root(args.eval_root, args.round)
    s1_path = root / "flowllm_refined_10000.pt"
    c01_summary_path = root / "scafdpo64_flowllm_c01_summary.json"
    s1s2_root = root / "scafdpo64_flowllm_s1s2"
    s1s2_csv_path = s1s2_root / "scafdpo64_s1s2_metrics.csv"
    s1s2_summary_path = s1s2_root / "scafdpo64_s1s2_summary.json"
    relax_path = s1s2_root / "chgnet_exact_scafvpa_contract/chgnet_relax_records_all.jsonl"
    required = [
        s1_path,
        c01_summary_path,
        s1s2_csv_path,
        s1s2_summary_path,
        relax_path,
        HULL,
        hull_lock,
        mp20_index,
        MP20_TEST,
        benchmark_kernels.CRYSTALLLM_EVAL_UTIL,
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing final-metric inputs: " + "; ".join(missing))

    s1_values = torch_load(s1_path)
    if not isinstance(s1_values, list) or len(s1_values) != EXPECTED:
        raise RuntimeError("S1 PT must contain exactly 10000 rows")
    s1_by_id = {int(row["sample_id"]): row for row in s1_values}
    if set(s1_by_id) != set(range(EXPECTED)):
        raise RuntimeError("S1 sample IDs must be exactly 0..9999")
    s1_rows = [
        {
            "candidate_id": f"flowllm-s1s2-{sample_id:05d}",
            "raw_generation_id": str(sample_id),
            "s1_structure": structure_from_s1(s1_by_id[sample_id]).as_dict(),
        }
        for sample_id in range(EXPECTED)
    ]

    validity = benchmark_kernels.s1_validity(s1_rows, expected_count=EXPECTED)
    validity["stage"] = "S1_RFM_output"
    validity["combined"] = combined_s1_validity(s1_rows)
    generated, generated_audit = benchmark.generated_s1_crystals(s1_rows)
    references, reference_audit = benchmark.test_crystals(MP20_TEST)
    cov = benchmark.compute_cov_metrics(
        generated,
        references,
        num_generated=EXPECTED,
        compute_cov_kernel=benchmark_kernels.compute_cov,
    )
    cov["stage"] = "S1_RFM_output"
    cov["generated_audit"] = generated_audit
    cov["reference_audit"] = reference_audit

    metric_frame = pd.read_csv(s1s2_csv_path)
    if len(metric_frame) != EXPECTED or metric_frame["sample_id"].nunique() != EXPECTED:
        raise RuntimeError("S1S2 metric CSV must contain 10000 unique sample IDs")
    metrics = {int(row.sample_id): row for row in metric_frame.itertuples(index=False)}
    relax_results = {str(row["candidate_id"]): row for row in read_jsonl(relax_path)}
    submitted_ids = {
        f"flowllm-s1s2-{sample_id:05d}"
        for sample_id, row in metrics.items()
        if strict_csv_bool(row.chgnet_submitted, field="chgnet_submitted")
    }
    if set(relax_results) != submitted_ids:
        missing_results = sorted(submitted_ids - set(relax_results))
        extra_results = sorted(set(relax_results) - submitted_ids)
        raise RuntimeError(
            f"CHGNet result universe mismatch: missing={missing_results[:10]}, extra={extra_results[:10]}"
        )
    diagram, hull_audit = load_verified_phase_diagram(HULL, hull_lock)
    hull_lock_sha = read_json(hull_lock)["sha256"]

    final_rows: list[dict[str, Any]] = []
    for sample_id in range(EXPECTED):
        candidate_id = f"flowllm-s1s2-{sample_id:05d}"
        metric = metrics[sample_id]
        result = relax_results.get(candidate_id)
        row: dict[str, Any] = {
            "sample_id": sample_id,
            "candidate_id": candidate_id,
            "raw_generation_id": str(sample_id),
            "strict_relax_success": strict_csv_bool(
                metric.strict_relax_success, field="strict_relax_success"
            ),
            "s2_structure": None,
            "novelty_valid": False,
            "novelty_tier": "NX",
            "mixed_proxy_valid": False,
            "mixed_proxy_tier": "MHX",
        }
        if result is not None:
            for field in (
                "runtime_success",
                "optimizer_steps",
                "max_force_eV_per_A",
                "initial_energy_total_eV",
                "final_energy_total_eV",
                "final_energy_per_atom_eV",
            ):
                row[field] = result.get(field)
        if row["strict_relax_success"] and result is None:
            raise RuntimeError(f"strict success has no CHGNet result: {candidate_id}")
        if row["strict_relax_success"] and result and result.get("s2_structure"):
            compact = result["s2_structure"]
            payload = compact.get("pymatgen_structure") or compact
            from pymatgen.core import Structure

            structure = Structure.from_dict(payload)
            row["s2_structure"] = structure.as_dict()
            row.update(
                mixed_proxy_v2(
                    final_energy_total_eV=float(result["final_energy_total_eV"]),
                    natom=len(structure),
                    composition=structure.composition,
                    phase_diagram=diagram,
                    hull_lock_sha256=hull_lock_sha,
                    chgnet_checkpoint_sha256=CHGNET_WEIGHT_SHA256,
                )
            )
            row.update(novelty_against_mp20_v2(structure, mp20_index))
        final_rows.append(row)
        if (sample_id + 1) % 250 == 0:
            print(f"FINAL_METRICS={sample_id + 1}/{EXPECTED}", flush=True)

    s2 = benchmark.summarize_s2_benchmark(final_rows)
    proxy_values = [
        float(row["mixed_proxy_eV_per_atom"])
        for row in final_rows
        if row.get("mixed_proxy_valid")
        and isinstance(row.get("mixed_proxy_eV_per_atom"), (int, float))
        and np.isfinite(float(row["mixed_proxy_eV_per_atom"]))
    ]
    stable_count = sum(value < 0.0 for value in proxy_values)
    metastable_count = sum(value < 0.1 for value in proxy_values)
    s2["stability"] = {
        "metric_name": "CHGNet--MP hull mixed proxy",
        "strict_thermodynamic_stability_claim": False,
        "valid_proxy_count": len(proxy_values),
        "stable_criterion": "mixed_proxy_eV_per_atom < 0.0",
        "stable_count": stable_count,
        "stable_yield_over_10000": stable_count / EXPECTED,
        "metastable_criterion": "mixed_proxy_eV_per_atom < 0.1",
        "metastable_count": metastable_count,
        "metastable_yield_over_10000": metastable_count / EXPECTED,
    }
    final_summary = {
        "schema": "scafdpo64_flowllm_main_metrics_v2",
        "round": args.round,
        "N_gen": EXPECTED,
        "stage_order": [
            "S0_SFT" if args.round == "round0" else "S0_FLOW_DPO",
            "Niggli",
            "S1_RFM0",
            "S2_CHGNet500",
        ],
        "c01": read_json(c01_summary_path),
        "c12_and_chgnet": read_json(s1s2_summary_path),
        "s1_validity": validity,
        "s1_cov": cov,
        "cov_test_reference": cov_reference,
        "s2_benchmark": s2,
        "hull_audit": hull_audit,
        "mp20_index_audit": mp20_index_audit,
        "implementation_provenance": {
            "metric_kernel": metric_implementation,
            "benchmark_module": {
                "path": str(FULLTRAIN_BENCHMARK),
                "sha256": common.sha256_file(FULLTRAIN_BENCHMARK),
            },
            "benchmark_kernels": {
                "path": str(Path(benchmark_kernels.__file__).resolve()),
                "sha256": common.sha256_file(Path(benchmark_kernels.__file__).resolve()),
            },
            "composition_scaler_source": {
                "path": str(benchmark_kernels.CRYSTALLLM_EVAL_UTIL.resolve()),
                "sha256": common.sha256_file(benchmark_kernels.CRYSTALLLM_EVAL_UTIL),
            },
        },
        "claims": {
            "strict_DFT_stability": False,
            "stability_reported": "CHGNet--MP mixed proxy only",
            "SUN_MSUN_denominator": EXPECTED,
        },
    }
    row_path = root / "scafdpo64_flowllm_final_per_sample.jsonl"
    temporary_rows = row_path.with_suffix(".jsonl.tmp")
    with temporary_rows.open("w", encoding="utf-8") as handle:
        for row in final_rows:
            handle.write(
                json.dumps(jsonable(row), ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
            )
    os.replace(temporary_rows, row_path)
    common.json_dump_atomic(root / "scafdpo64_flowllm_final_summary.json", jsonable(final_summary))
    print(json.dumps(jsonable(final_summary), ensure_ascii=False, indent=2, sort_keys=True), flush=True)
    print("SCAFDPO64_FLOWLLM_FINAL_METRICS=PASS", flush=True)


if __name__ == "__main__":
    main()
