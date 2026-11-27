"""Frozen 64-bin Origin benchmark metrics for S1 COV and S2 SUN/MSUN.

The module intentionally distinguishes two non-interchangeable evaluations:
S1 Diffusion structures are compared with MP20 test.csv for COV, while S2
CHGNet-relaxed structures are used for novelty, uniqueness and CHGNet--MP
hull-proxy SUN/MSUN.  No scaler is fitted here.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from shared.runtime_support.dpo_candidate_io import file_fingerprint, read_json, read_jsonl, stable_json_sha256, write_json_atomic
from shared.rtmp_preference_mining.dpo_v2_evaluation import UNIQUENESS_MATCHER_CONFIG, cluster_structures_v2
from shared.generation_evaluation.dpo_v3_analysis import compare_rollout_records_v3


# Retained for the historical RFM compatibility audit; metric denominators use loaded row counts.
EXPECTED_GENERATED_COUNT = 10_000
COV_STRUCTURE_CUTOFF = 0.4
COV_COMPOSITION_CUTOFF = 10.0


@dataclass(frozen=True)
class FingerprintCrystal:
    """The two attributes consumed by models_ddpm.eval_utils.compute_cov."""

    struct_fp: Any
    comp_fp: Any


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def require_generated_universe(
    rows: Sequence[Mapping[str, Any]], *, label: str, expected_count: int | None = None,
) -> None:
    raw_ids = [str(row.get("raw_generation_id", "")) for row in rows]
    if not rows or "" in raw_ids or len(set(raw_ids)) != len(rows):
        raise RuntimeError(f"{label} must contain nonempty, unique raw_generation_id values")
    if expected_count is not None and len(rows) != expected_count:
        raise RuntimeError(f"{label}: expected {expected_count} rows, observed {len(rows)}")


def verify_novelty_matcher_provenance(
    rows: Sequence[Mapping[str, Any]], *, expected_hash: str, label: str,
) -> dict[str, Any]:
    """Audit matcher provenance without rejecting historical non-evaluated rows.

    The original 64-bin materializer/Fresh fallback omitted the matcher hash
    only when no strict S2 structure reached the novelty evaluator.  Such a
    row is explicitly ``NX`` and cannot contribute to novelty, uniqueness, or
    either SUN numerator.  All evaluated rows, and every other missing or
    non-frozen value, remain fail-closed.
    """

    frozen_count = 0
    legacy_ids: list[str] = []
    for row in rows:
        observed = row.get("novelty_matcher_sha256")
        if observed == expected_hash:
            frozen_count += 1
            continue
        is_legacy_not_evaluated = (
            observed in (None, "")
            and row.get("novelty_valid") is False
            and row.get("novelty_tier") == "NX"
            and row.get("strict_relax_success") is False
            and row.get("mixed_proxy_valid") is False
        )
        if is_legacy_not_evaluated:
            legacy_ids.append(str(row.get("candidate_id", "")))
            continue
        candidate_id = str(row.get("candidate_id", ""))
        if observed in (None, ""):
            raise RuntimeError(
                f"{label}: missing novelty_matcher_sha256 outside the strictly non-evaluated NX fallback: {candidate_id}"
            )
        raise RuntimeError(
            f"{label}: unexpected novelty_matcher_sha256 for {candidate_id}: {observed!r}"
        )
    if "" in legacy_ids or len(legacy_ids) != len(set(legacy_ids)):
        raise RuntimeError(f"{label}: invalid candidate_id in legacy novelty provenance fallback")
    return {
        "schema": "scafvpa_novelty_matcher_provenance_v2",
        "expected_matcher_sha256": expected_hash,
        "frozen_hash_count": frozen_count,
        "legacy_not_evaluated_missing_hash_count": len(legacy_ids),
        "legacy_not_evaluated_candidate_ids": sorted(legacy_ids),
        "legacy_missing_hash_semantics": (
            "novelty evaluator was not reached: novelty_valid=false, novelty_tier=NX, "
            "strict_relax_success=false, mixed_proxy_valid=false"
        ),
    }


def sampling_contract(metadata_path: Path, *, num_generated: int) -> dict[str, Any]:
    metadata_path = Path(metadata_path)
    if not metadata_path.is_file():
        raise FileNotFoundError(f"sampling metadata is missing: {metadata_path}")
    metadata = read_json(metadata_path)
    expected = {
        "require_stage2_eligible": True,
        "target_stage2_eligible_count": num_generated,
        "num_stage2_eligible": num_generated,
        "temperature": 0.7,
        "top_p": 0.9,
        "seed": 0,
        "llm_batch_size": 64,
        "max_new_tokens": 512,
        "min_atomic_number": 1,
        "max_atomic_number_exclusive": 100,
        "min_natoms": 1,
        "max_natoms": 20,
    }
    observed = {name: metadata.get(name) for name in expected}
    if observed != expected:
        raise RuntimeError(f"Round0/Fresh sampling parameters differ from the frozen contract: expected={expected}, observed={observed}")
    attempts = metadata.get("num_generation_attempts")
    if not isinstance(attempts, int) or attempts < num_generated:
        raise RuntimeError("sampling metadata has an invalid num_generation_attempts")
    return {
        "metadata": file_fingerprint(metadata_path),
        "generation_attempts": attempts,
        "stage2_eligible_count": num_generated,
        "stage2_eligibility_rate": num_generated / attempts,
    }


def crystalnn_mean_site_fingerprint(crystalnn: Any, structure: Any) -> np.ndarray:
    """CDVAE/CrysLLMGen structure fingerprint: mean of all site fingerprints."""

    site_fps = [crystalnn.featurize(structure, site_index) for site_index in range(len(structure))]
    if not site_fps:
        raise ValueError("CrystalNN COV fingerprint requires at least one structure site")
    fingerprint = np.array(site_fps).mean(axis=0)
    if fingerprint.ndim != 1 or not np.all(np.isfinite(fingerprint)):
        raise ValueError("CrystalNN COV fingerprint is not a finite one-dimensional vector")
    return fingerprint


def build_fingerprint_functions() -> tuple[Callable[[Any], Any], Callable[[Any], Any]]:
    """Use the CDVAE/CrysLLMGen CrystalNN-ops and Magpie feature definitions."""

    try:
        from matminer.featurizers.composition import ElementProperty
        from matminer.featurizers.site import CrystalNNFingerprint
    except ImportError as exc:
        raise RuntimeError("COV requires matminer CrystalNNFingerprint and ElementProperty(Magpie)") from exc
    structure_featurizer = CrystalNNFingerprint.from_preset("ops")
    composition_featurizer = ElementProperty.from_preset("magpie")
    return (
        lambda structure: crystalnn_mean_site_fingerprint(structure_featurizer, structure),
        composition_featurizer.featurize,
    )


def fingerprint_structure(structure: Any, *, structure_fp: Callable[[Any], Any], composition_fp: Callable[[Any], Any]) -> FingerprintCrystal:
    """Compute the exact two feature vectors required by the existing COV kernel."""

    return FingerprintCrystal(
        struct_fp=structure_fp(structure),
        comp_fp=composition_fp(structure.composition),
    )


def generated_s1_crystals(rows: Sequence[Mapping[str, Any]]) -> tuple[list[FingerprintCrystal], dict[str, int]]:
    from pymatgen.core import Structure

    structure_fp, composition_fp = build_fingerprint_functions()
    crystals: list[FingerprintCrystal] = []
    failed = 0
    for row in rows:
        try:
            payload = row.get("s1_structure")
            if not isinstance(payload, Mapping):
                raise ValueError("missing_s1_structure")
            structure = Structure.from_dict(dict(payload))
            crystals.append(fingerprint_structure(structure, structure_fp=structure_fp, composition_fp=composition_fp))
        except Exception:
            # models_ddpm.eval_utils.compute_cov intentionally excludes a
            # generated record with either missing fingerprint, while retaining
            # the pre-filter N_gen denominator supplied below.
            crystals.append(FingerprintCrystal(struct_fp=None, comp_fp=None))
            failed += 1
    return crystals, {"total_s1_records": len(crystals), "fingerprint_invalid_generated": failed}


def test_crystals(test_csv: Path) -> tuple[list[FingerprintCrystal], dict[str, Any]]:
    from pymatgen.core import Structure

    test_csv = Path(test_csv)
    if not test_csv.is_file():
        raise FileNotFoundError(f"MP20 COV test.csv is missing: {test_csv}")
    structure_fp, composition_fp = build_fingerprint_functions()
    crystals: list[FingerprintCrystal] = []
    with test_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "cif" not in reader.fieldnames:
            raise RuntimeError("MP20 COV reference CSV must contain a cif column")
        for line_number, row in enumerate(reader, start=2):
            try:
                structure = Structure.from_str(str(row["cif"]), fmt="cif")
                crystals.append(fingerprint_structure(structure, structure_fp=structure_fp, composition_fp=composition_fp))
            except Exception as exc:
                raise RuntimeError(f"MP20 COV reference fingerprint failed at test.csv line {line_number}") from exc
    if not crystals:
        raise RuntimeError("MP20 COV test.csv is empty")
    return crystals, {"test_csv": file_fingerprint(test_csv), "num_test_crystals": len(crystals)}


def compute_cov_metrics(
    generated: Sequence[FingerprintCrystal],
    reference: Sequence[FingerprintCrystal],
    *,
    num_generated: int,
    compute_cov_kernel: Callable[..., tuple[dict[str, Any], dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Call the repository's existing COV distance kernel without altering its formula."""

    if num_generated <= 0:
        raise ValueError("COV denominator num_generated must be positive")
    valid = sum(item.struct_fp is not None and item.comp_fp is not None for item in generated)
    if valid == 0:
        raise RuntimeError("COV has no generated structure with both CrystalNN and Magpie fingerprints")
    if compute_cov_kernel is None:
        from shared.generation_evaluation.eval_utils import compute_cov as compute_cov_kernel
    metrics, distances = compute_cov_kernel(
        generated,
        reference,
        struc_cutoff=COV_STRUCTURE_CUTOFF,
        comp_cutoff=COV_COMPOSITION_CUTOFF,
        num_gen_crystals=num_generated,
    )
    return {
        "schema": "scafvpa_cov_mp20_v1",
        "stage": "S1_diffusion_output",
        "distance_definitions": {
            "structure": "Euclidean distance of mean CrystalNNFingerprint.from_preset('ops') across all sites",
            "composition": "Euclidean distance of standardized ElementProperty.from_preset('magpie')",
        },
        "thresholds": {"structure": COV_STRUCTURE_CUTOFF, "composition": COV_COMPOSITION_CUTOFF},
        "denominator": {"N_gen": num_generated, "generated_with_both_fingerprints": valid, "N_test": len(reference)},
        "metrics": metrics,
        "nearest_distance_vectors": distances,
    }


def s1_validity(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Use the repository's existing CrysLLMGen validity kernels on S1."""

    from pymatgen.core import Structure
    from shared.generation_evaluation.eval_utils import smact_validity, structure_validity

    num_generated = len(rows)
    structural_valid = compositional_valid = available = 0
    for row in rows:
        try:
            payload = row.get("s1_structure")
            if not isinstance(payload, Mapping):
                continue
            structure = Structure.from_dict(dict(payload))
            available += 1
            structural_valid += bool(structure_validity(structure, cutoff=0.5))
            elements = [int(site.specie.Z) for site in structure]
            unique, counts = [], []
            for atomic_number in sorted(set(elements)):
                unique.append(atomic_number)
                counts.append(elements.count(atomic_number))
            compositional_valid += bool(smact_validity(unique, counts))
        except Exception:
            continue
    return {
        "stage": "S1_diffusion_output",
        "N_gen": num_generated,
        "s1_structure_available": available,
        "structural_valid_count": structural_valid,
        "structural_valid_rate": structural_valid / num_generated,
        "compositional_valid_count": compositional_valid,
        "compositional_valid_rate": compositional_valid / num_generated,
        "structure_distance_cutoff_A": 0.5,
    }


def _s2_cluster_mapping(rows: Sequence[Mapping[str, Any]]) -> tuple[dict[str, str | None], dict[str, Any], list[dict[str, Any]]]:
    return cluster_structures_v2(
        rows,
        cluster_field="benchmark_s2_cluster_id",
        semantics="benchmark_generated_s2_uniqueness",
        input_predicate_name="strict_relax_success_with_s2_structure",
        predicate=lambda row: bool(row.get("strict_relax_success") and row.get("s2_structure")),
        matcher_config=UNIQUENESS_MATCHER_CONFIG,
    )


def summarize_s2_benchmark(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Calculate unique/novel and strict-threshold CHGNet--MP proxy SUN/MSUN."""

    require_generated_universe(rows, label="S2 benchmark rows")
    num_generated = len(rows)
    mapping, manifest, clusters = _s2_cluster_mapping(rows)
    unique_clusters = {cluster for cluster in mapping.values() if cluster is not None}
    novel = [row for row in rows if row.get("novelty_valid") and row.get("novelty_tier") == "N1"]
    energy_by_cluster: dict[str, list[float]] = {}
    for row in rows:
        cluster = mapping[str(row["candidate_id"])]
        energy = row.get("mixed_proxy_eV_per_atom")
        if cluster is None or not row.get("novelty_valid") or row.get("novelty_tier") != "N1" or not row.get("mixed_proxy_valid") or not _finite(energy):
            continue
        energy_by_cluster.setdefault(str(cluster), []).append(float(energy))
    sun_clusters = sorted(cluster for cluster, energies in energy_by_cluster.items() if any(value < 0.0 for value in energies))
    msun_clusters = sorted(cluster for cluster, energies in energy_by_cluster.items() if any(value < 0.1 for value in energies))
    tier_proxy_sun_clusters = {
        str(mapping[str(row["candidate_id"])])
        for row in rows
        if mapping[str(row["candidate_id"])] is not None
        and row.get("mixed_proxy_valid")
        and row.get("mixed_proxy_tier") == "MH0"
        and row.get("novelty_valid")
        and row.get("novelty_tier") == "N1"
    }
    tier_proxy_msun_clusters = {
        str(mapping[str(row["candidate_id"])])
        for row in rows
        if mapping[str(row["candidate_id"])] is not None
        and row.get("mixed_proxy_valid")
        and row.get("mixed_proxy_tier") in {"MH0", "MH1"}
        and row.get("novelty_valid")
        and row.get("novelty_tier") == "N1"
    }
    tiers = {tier: sum(row.get("mixed_proxy_tier") == tier for row in rows) for tier in ("MH0", "MH1", "MH2", "MHX")}
    forces = [float(row["max_force_eV_per_A"]) for row in rows if _finite(row.get("max_force_eV_per_A"))]
    steps = [int(row["optimizer_steps"]) for row in rows if isinstance(row.get("optimizer_steps"), int) and row["optimizer_steps"] >= 0]
    final_energy_total = [float(row["final_energy_total_eV"]) for row in rows if _finite(row.get("final_energy_total_eV"))]
    final_energy_per_atom = [float(row["final_energy_per_atom_eV"]) for row in rows if _finite(row.get("final_energy_per_atom_eV"))]
    hull_proxy = [float(row["mixed_proxy_eV_per_atom"]) for row in rows if row.get("mixed_proxy_valid") and _finite(row.get("mixed_proxy_eV_per_atom"))]

    def distribution(values: Sequence[float]) -> dict[str, Any]:
        if not values:
            return {"count": 0, "min": None, "mean": None, "median": None, "max": None}
        ordered = sorted(values)
        middle = len(ordered) // 2
        median = ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2
        return {
            "count": len(ordered),
            "min": ordered[0],
            "mean": sum(ordered) / len(ordered),
            "median": median,
            "max": ordered[-1],
        }
    return {
        "schema": "scafvpa_s2_chgnet_mp_benchmark_v1",
        "stage": "S2_chgnet_relaxed",
        "N_gen": num_generated,
        "novelty": {
            "reference": "MP20 standardized train; existing frozen SpeciesComparator matcher result",
            "novel_count": len(novel), "novel_rate": len(novel) / num_generated,
        },
        "uniqueness": {
            "reference": "current generated S2 set",
            "matcher": UNIQUENESS_MATCHER_CONFIG,
            "unique_s2_cluster_count": len(unique_clusters),
            "unique_rate": len(unique_clusters) / num_generated,
            "cluster_manifest": manifest,
            "clusters": clusters,
        },
        "proxy_energy_tiers": tiers,
        "energy_distributions": {
            "CHGNet_final_energy_total_eV": distribution(final_energy_total),
            "CHGNet_final_energy_per_atom_eV": distribution(final_energy_per_atom),
            "CHGNet_MP_hull_proxy_eV_per_atom": {
                **distribution(hull_proxy),
                "strict_thermodynamic_stability_claim": False,
                "definition": "mixed_proxy_eV_per_atom from CHGNet-relaxed S2 energy and the frozen MP hull reference",
            },
        },
        "tier_proxy_sun": {
            "metric_name": "mixed-proxy SUN (tier definition)",
            "strict_thermodynamic_stability_claim": False,
            "criterion": "mixed_proxy_tier=MH0 AND novelty=N1 AND unique generated S2 cluster",
            "unique_cluster_count": len(tier_proxy_sun_clusters),
            "N_gen": num_generated,
            "yield": len(tier_proxy_sun_clusters) / num_generated,
        },
        "tier_proxy_msun": {
            "metric_name": "mixed-proxy MSUN (tier definition)",
            "strict_thermodynamic_stability_claim": False,
            "criterion": "mixed_proxy_tier in {MH0,MH1} AND novelty=N1 AND unique generated S2 cluster",
            "unique_cluster_count": len(tier_proxy_msun_clusters),
            "N_gen": num_generated,
            "yield": len(tier_proxy_msun_clusters) / num_generated,
        },
        "sun": {
            "metric_name": "CHGNet--MP proxy SUN",
            "strict_thermodynamic_stability_claim": False,
            "criterion": "mixed_proxy_eV_per_atom < 0.0 AND novelty=N1 AND unique generated S2 cluster",
            "unique_cluster_count": len(sun_clusters),
            "N_gen": num_generated,
            "yield": len(sun_clusters) / num_generated,
        },
        "msun": {
            "metric_name": "CHGNet--MP proxy MSUN",
            "strict_thermodynamic_stability_claim": False,
            "criterion": "mixed_proxy_eV_per_atom < 0.1 AND novelty=N1 AND unique generated S2 cluster",
            "unique_cluster_count": len(msun_clusters),
            "N_gen": num_generated,
            "yield": len(msun_clusters) / num_generated,
        },
        "chgnet": {
            "strict_success_count": sum(bool(row.get("strict_relax_success")) for row in rows),
            "strict_success_rate": sum(bool(row.get("strict_relax_success")) for row in rows) / num_generated,
            "optimizer_steps": distribution([float(value) for value in steps]),
            "max_force_eV_per_A": distribution(forces),
        },
    }


def benchmark(
    *,
    round0_metrics: Path,
    fresh_metrics: Path,
    round0_raw_metadata: Path,
    fresh_raw_metadata: Path,
    scaler_contract: Path,
    preference_contract: Path,
    mp20_test_csv: Path,
    mp20_train_jsonl: Path,
    output: Path,
    base_contract_path: Path,
    expected_generated_count: int | None = None,
) -> dict[str, Any]:
    if expected_generated_count is not None and expected_generated_count <= 0:
        raise ValueError("--expected-generated-count must be positive")
    round0_metrics, fresh_metrics = Path(round0_metrics), Path(fresh_metrics)
    if not Path(mp20_train_jsonl).is_file():
        raise FileNotFoundError(f"MP20 standardized training JSONL is missing: {mp20_train_jsonl}")
    for path in (round0_metrics, fresh_metrics, Path(scaler_contract), Path(preference_contract)):
        if not path.is_file():
            raise FileNotFoundError(f"benchmark metrics input is missing: {path}")
    round0, fresh = list(read_jsonl(round0_metrics)), list(read_jsonl(fresh_metrics))
    require_generated_universe(round0, label="Round0 benchmark rows", expected_count=expected_generated_count)
    require_generated_universe(fresh, label="DPO Fresh benchmark rows", expected_count=expected_generated_count)
    scaler = read_json(scaler_contract)
    scaler_hash = str(scaler.get("group_scaler_contract_sha256", ""))
    if not scaler_hash or {str(row.get("group_scaler_contract_sha256", "")) for row in [*round0, *fresh]} != {scaler_hash}:
        raise RuntimeError("Round0 and Fresh must both use the same frozen Origin-only scaler contract")
    preference = read_json(preference_contract)
    q25 = preference.get("repair_tiers", {}).get("q25")
    if not _finite(q25):
        raise RuntimeError("Origin-only preference contract lacks finite repair_tiers.q25")
    base_contract_path = Path(base_contract_path)
    base_contract = read_json(base_contract_path)
    expected_train = base_contract.get("mp20_volume_per_atom_domain_support_A3", {}).get("source")
    observed_train = file_fingerprint(Path(mp20_train_jsonl))
    if not isinstance(expected_train, Mapping) or any(
        expected_train.get(key) != observed_train.get(key) for key in ("bytes", "sha256")
    ):
        raise RuntimeError("benchmark MP20 train reference differs from the frozen physical-evaluation base contract")
    novelty_matcher_hash = stable_json_sha256(UNIQUENESS_MATCHER_CONFIG)
    novelty_provenance = {
        "round0": verify_novelty_matcher_provenance(
            round0, expected_hash=novelty_matcher_hash, label="Round0"
        ),
        "fresh": verify_novelty_matcher_provenance(
            fresh, expected_hash=novelty_matcher_hash, label="DPO Fresh"
        ),
    }
    round0_sampling = sampling_contract(round0_raw_metadata, num_generated=len(round0))
    fresh_sampling = sampling_contract(fresh_raw_metadata, num_generated=len(fresh))
    reference, reference_contract = test_crystals(Path(mp20_test_csv))
    round0_crystals, round0_fp = generated_s1_crystals(round0)
    fresh_crystals, fresh_fp = generated_s1_crystals(fresh)
    result = {
        "schema": "scafvpa_64bin_origin_benchmark_v2",
        "fixed_inputs": {
            "round0_metrics": file_fingerprint(round0_metrics),
            "fresh_metrics": file_fingerprint(fresh_metrics),
            "round0_sampling": round0_sampling,
            "fresh_sampling": fresh_sampling,
            "scaler_contract": file_fingerprint(Path(scaler_contract)),
            "preference_contract": file_fingerprint(Path(preference_contract)),
            "mp20_train_jsonl": observed_train,
            "physical_evaluation_base_contract": file_fingerprint(base_contract_path),
            "mp20_test": reference_contract,
            "cov_kernel": file_fingerprint(Path("/yourpath") / 'shared/generation_evaluation/eval_utils.py'),
            "novelty_matcher_provenance": novelty_provenance,
        },
        "cov": {
            "round0": {**compute_cov_metrics(round0_crystals, reference, num_generated=len(round0)), "fingerprints": round0_fp},
            "fresh": {**compute_cov_metrics(fresh_crystals, reference, num_generated=len(fresh)), "fingerprints": fresh_fp},
        },
        "s1_validity": {"round0": s1_validity(round0), "fresh": s1_validity(fresh)},
        "s2_benchmark": {"round0": summarize_s2_benchmark(round0), "fresh": summarize_s2_benchmark(fresh)},
        "repair_metrics": compare_rollout_records_v3(round0, fresh, round0_q25=float(q25)),
    }
    result["scientific_content_sha256"] = stable_json_sha256(result)
    write_json_atomic(Path(output), result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen ScafVPA 64-bin Origin benchmark metrics")
    parser.add_argument("--round0-metrics", type=Path, required=True)
    parser.add_argument("--fresh-metrics", type=Path, required=True)
    parser.add_argument("--round0-raw-metadata", type=Path, required=True)
    parser.add_argument("--fresh-raw-metadata", type=Path, required=True)
    parser.add_argument("--scaler-contract", type=Path, required=True)
    parser.add_argument("--preference-contract", type=Path, required=True)
    parser.add_argument("--mp20-test-csv", type=Path, required=True)
    parser.add_argument("--mp20-train-jsonl", type=Path, required=True)
    parser.add_argument("--base-contract", dest="base_contract_path", type=Path, required=True, help="physical-evaluation contract binding the supplied MP20 training reference")
    parser.add_argument("--expected-generated-count", type=int, default=None, help="optional expected rows per rollout; metric denominators always use loaded row counts")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(benchmark(**vars(args)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
