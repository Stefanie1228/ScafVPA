"""Frozen scientific contracts and filesystem layout for ScafVPA RTMP_V3.

V3 deliberately keeps its writable roots separate from V2.  V2 is a read-only
source of round0 physical calculations; fitted V2 split/preference fields are
never part of the V3 source projection.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from shared.runtime_support.dpo_candidate_io import stable_json_sha256
from shared.runtime_support.scafvpa_64bin_contract import SFT_ROOT


V3_EXPERIMENTS = ("origin_D7", "g2_v4_k64", "g2_v4_k512")
EXPECTED_ROLLOUT_SIZE_V3 = 10_000
# ``golden_v3`` through ``golden_v3_r5`` are immutable historical approvals.
# r6 binds the V3-only 1024-token no-truncation contract and full formal audit.
GOLDEN_DIRECTORY_V3 = "golden_v3_r6"


@dataclass(frozen=True)
class V3Paths:
    code_root: Path = Path('/yourpath')
    source_v2_root: Path = SFT_ROOT / "dpo_metrics"
    prepare_root: Path = SFT_ROOT / "dpo_prepare_v3"
    log_root: Path = SFT_ROOT / "logs" / "dpo_prepare_v3"
    adapter_root: Path = SFT_ROOT / "dpo_adapter_v3"
    fresh_root: Path = SFT_ROOT / "dpo_fresh_rollouts_v3"


V3_PATHS = V3Paths()


THRESHOLD_ORIGIN = {
    "threshold_type": "engineering_frozen_v3",
    "source": "ScafVPA main experiment design",
    "scope": "RTMP_V3 round0 and corresponding fresh rollout",
}


ROW_ORDER_CONTRACT_V3 = {
    "schema": "scafvpa_row_order_contract_v3",
    "candidate_rows": "candidate_id ascending",
    "candidate_pairs": "unordered candidate IDs ascending; index-owner order is non-scientific",
    "sqlite_edges": "split,family_rank,level_rank,nuisance_sort,delta_c01_sort DESC,pair_unique_key,candidate_pair_key",
    "dpo_export": "pair_unique_key ascending within split",
}
ROW_ORDER_CONTRACT_V3_SHA256 = stable_json_sha256(ROW_ORDER_CONTRACT_V3)


def threshold_record(value: Any, *, unit: str, scope: str) -> dict[str, Any]:
    return {"value": value, "unit": unit, **THRESHOLD_ORIGIN, "scope": scope}


RECALL_CONFIG_V3 = {
    "schema": "scafvpa_recall_config_v3",
    "canonical_json_version": "scafvpa_canonical_json_v1",
    "float_serialization_policy": "python_json_shortest_roundtrip_finite_only",
    "row_order_contract_sha256": ROW_ORDER_CONTRACT_V3_SHA256,
    "allowed_modes": ["L4a", "L4b"],
    "automatic_mode_switch_forbidden": True,
    "three_group_shared_mode_required": True,
    "l4a": {"element_jaccard_min": 1.0 / 3.0, "composition_tv_max": 0.50},
    "l4b": {"element_jaccard_min": 0.20, "composition_tv_max": 0.50},
    "operational_pair_target": {
        "minimum": 3000,
        "maximum": 5000,
        "hard_gate": False,
        **THRESHOLD_ORIGIN,
    },
    "threshold_metadata": {
        "l4a_element_jaccard": threshold_record(1.0 / 3.0, unit="set Jaccard", scope="L4a recall"),
        "l4b_element_jaccard": threshold_record(0.20, unit="set Jaccard", scope="L4b recall"),
        "l4_composition_tv": threshold_record(0.50, unit="dimensionless", scope="L4a/L4b hard gate"),
    },
}


PAIR_CONFIG_V3 = {
    "schema": "scafvpa_pair_config_v3",
    "canonical_json_version": "scafvpa_canonical_json_v1",
    "float_serialization_policy": "python_json_shortest_roundtrip_finite_only",
    "row_order_contract_sha256": ROW_ORDER_CONTRACT_V3_SHA256,
    "mixed_proxy_caliper_eV_per_atom": 0.02,
    "token_relative_caliper": 0.10,
    "l1_vpa_relative_caliper": 0.05,
    "l2_l3_l4_vpa_relative_caliper": 0.10,
    "l3_composition_tv_caliper": 0.25,
    "l4_composition_tv_caliper": 0.50,
    "m_adj": {"coefficient": 0.20, "minimum": 0.03, "maximum": 0.20},
    "m_same": {"coefficient": 0.20, "minimum": 0.05, "maximum": 0.25},
    "sampling_recipe": {
        "R0": {"R0->R1": 1, "R0->R2": 2, "R0->R0": 1},
        "R1": {"R1->R2": 2, "R1->R1": 1},
        "R2": {"R2->R2": 1},
    },
    "caps": {
        "candidate_chosen": 4,
        "candidate_rejected": 8,
        "candidate_total": 10,
        "scaffold_chosen": 4,
        "scaffold_rejected": 8,
        "scaffold_total": 10,
        "chosen_unique_candidates_per_cluster": 4,
        "cluster_participation": 20,
    },
    "quota": {"min_core_fraction": 0.60, "max_single_aux_fraction": 0.30, "max_dual_aux_fraction": 0.10},
    "linear_nuisance_auc_gate": 0.60,
    "validation_counts_hard_gate": False,
    "threshold_metadata": {
        "normalization_percentile": threshold_record(95, unit="percentile", scope="group train-only repair scales"),
        "normalization_clip": threshold_record(2.0, unit="normalized component", scope="C01/C12"),
        "component_weights": threshold_record({"dX": 0.5, "dG": 0.5}, unit="fraction", scope="C01/C12"),
        "iqr_coefficient": threshold_record(0.20, unit="IQR multiplier", scope="m_adj/m_same/epsilon12"),
        "m_adj_bounds": threshold_record([0.03, 0.20], unit="normalized C01", scope="adjacent repair-tier channels"),
        "m_same_bounds": threshold_record([0.05, 0.25], unit="normalized C01", scope="same repair-tier channels"),
        "epsilon12_bounds": threshold_record([0.05, 0.20], unit="normalized C12", scope="Q0/Qplus classification"),
        "u12_multiplier": threshold_record(2.0, unit="epsilon12 multiplier", scope="Qplus upper bound"),
        "mixed_proxy_mh1_upper": threshold_record(0.10, unit="eV/atom", scope="MH1 tier audit inherited from V2 evaluation"),
        "mixed_proxy_caliper": threshold_record(0.02, unit="eV/atom", scope="same-tier MH pair matching"),
        "token_relative_caliper": threshold_record(0.10, unit="relative difference", scope="L1-L4 matching"),
        "l1_vpa_relative_caliper": threshold_record(0.05, unit="relative difference", scope="L1 matching"),
        "l2_l3_l4_vpa_relative_caliper": threshold_record(0.10, unit="relative difference", scope="L2-L4 matching"),
        "l3_composition_tv": threshold_record(0.25, unit="dimensionless", scope="L3 matching"),
        "l4_composition_tv": threshold_record(0.50, unit="dimensionless", scope="L4 recall"),
        "family_quota": threshold_record(
            {"min_core": 0.60, "max_single_aux": 0.30, "max_dual_aux": 0.10},
            unit="selected-pair fraction", scope="split-specific selection",
        ),
        "linear_nuisance_auc": threshold_record(0.60, unit="ROC AUC", scope="train core export gate"),
        "caps": threshold_record({
            "candidate": [4, 8, 10], "scaffold": [4, 8, 10],
            "chosen_per_cluster": 4, "cluster_participation": 20,
        }, unit="selected edges", scope="split-specific selection"),
        "pair_count_targets": threshold_record([3000, 5000], unit="pairs", scope="report only; never a hard gate"),
    },
}


RECALL_CONFIG_V3_SHA256 = stable_json_sha256(RECALL_CONFIG_V3)
PAIR_CONFIG_V3_SHA256 = stable_json_sha256(PAIR_CONFIG_V3)


def scientific_contract(payload: Mapping[str, Any], *, schema: str) -> dict[str, Any]:
    """Attach canonical-serialization metadata and a content hash."""

    result = {
        "schema": schema,
        "canonical_json_version": "scafvpa_canonical_json_v1",
        "float_serialization_policy": "python_json_shortest_roundtrip_finite_only",
        **dict(payload),
    }
    result["scientific_content_sha256"] = stable_json_sha256(result)
    return result
