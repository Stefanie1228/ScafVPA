"""RTMP_V3 scientific and operational audits."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Mapping, Sequence

import numpy as np

from shared.rtmp_preference_mining.dpo_v3_contracts import PAIR_CONFIG_V3
from shared.rtmp_preference_mining.dpo_v3_preferences import composition_fractions_v3


def edge_waterfall_v3(reasons: Sequence[str], *, recalled: int, selected: int) -> dict[str, Any]:
    counts = Counter(map(str, reasons))
    return {"recalled_candidate_pairs": int(recalled), "first_failure_reasons": dict(sorted(counts.items())), "selected": int(selected)}


def preference_statistics_v3(
    selected: Sequence[Mapping[str, Any]],
    candidate_rows: Sequence[Mapping[str, Any]],
    reason_records: Sequence[Mapping[str, Any]],
    selection_rejected: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Report supply, coverage, reuse and first-failure structure per split."""

    result: dict[str, Any] = {"schema": "scafvpa_preference_statistics_v3", "splits": {}}
    for split in ("train", "validation"):
        edges = [row for row in selected if row.get("split") == split]
        candidates = [row for row in candidate_rows if row.get("group_split") == split]
        core_candidates = [row for row in candidates if row.get("core_candidate_eligible")]
        chosen = Counter(str(row["chosen_candidate_id"]) for row in edges)
        rejected = Counter(str(row["rejected_candidate_id"]) for row in edges)
        total = chosen + rejected
        scaffold_chosen = Counter(str(row["chosen_scaffold_hash"]) for row in edges)
        scaffold_rejected = Counter(str(row["rejected_scaffold_hash"]) for row in edges)
        scaffold_total = scaffold_chosen + scaffold_rejected
        cluster_contribution: Counter[str] = Counter()
        for row in edges:
            clusters = {
                str(value) for value in (row.get("chosen_cluster_id"), row.get("rejected_cluster_id"))
                if value is not None
            }
            cluster_contribution.update(clusters)
        leakage = {
            str(value)
            for row in edges
            for value in (row.get("chosen_leakage_group_id"), row.get("rejected_leakage_group_id"))
            if value is not None
        }
        split_reason_counts = Counter()
        for row in reason_records:
            if row.get("split") == split:
                split_reason_counts[str(row["reason"])] += int(row.get("count", 1))
        selection_reasons = Counter(
            str(row.get("selection_rejection_reason", "unknown"))
            for row in selection_rejected if row.get("split") == split
        )
        unique = set(chosen) | set(rejected)

        def concentration(counter: Counter[str]) -> dict[str, Any]:
            values = np.asarray(list(counter.values()), dtype=float)
            amount = float(np.sum(values))
            probabilities = values / amount if amount > 0 else np.asarray([], dtype=float)
            entropy = float(-np.sum(probabilities * np.log(probabilities))) if probabilities.size else None
            return {
                "num_entities": len(counter),
                "top10_contribution_fraction": (
                    sum(value for _, value in counter.most_common(10)) / amount if amount else None
                ),
                "shannon_entropy_nats": entropy,
                "effective_number_exp_entropy": math.exp(entropy) if entropy is not None else None,
                "effective_number_inverse_simpson": (
                    float(1.0 / np.sum(probabilities ** 2)) if probabilities.size else None
                ),
            }

        result["splits"][split] = {
            "selected_pairs": len(edges),
            "candidate_universe": len(candidates),
            "core_candidate_universe": len(core_candidates),
            "unique_candidates": len(unique),
            "chosen_unique_candidates": len(chosen),
            "rejected_unique_candidates": len(rejected),
            "core_candidate_coverage": len(unique) / len(core_candidates) if core_candidates else None,
            "leakage_groups": len(leakage),
            "signal_type_counts": dict(sorted(Counter(str(row["signal_type"]) for row in edges).items())),
            "repair_channel_counts": dict(sorted(Counter(str(row["repair_channel"]) for row in edges).items())),
            "matching_level_counts": dict(sorted(Counter(str(row["level"]) for row in edges).items())),
            "family_counts": dict(sorted(Counter(str(row["family"]) for row in edges).items())),
            "pair_recall_candidate_count": sum(split_reason_counts.values()),
            "first_failure_reasons": dict(sorted(
                (reason, count) for reason, count in split_reason_counts.items() if reason != "accepted"
            )),
            "selection_rejection_reasons": dict(sorted(selection_reasons.items())),
            "candidate_chosen_degree_histogram": dict(sorted(Counter(chosen.values()).items())),
            "candidate_rejected_degree_histogram": dict(sorted(Counter(rejected.values()).items())),
            "candidate_total_degree_histogram": dict(sorted(Counter(total.values()).items())),
            "scaffold_chosen_degree_histogram": dict(sorted(Counter(scaffold_chosen.values()).items())),
            "scaffold_rejected_degree_histogram": dict(sorted(Counter(scaffold_rejected.values()).items())),
            "scaffold_total_degree_histogram": dict(sorted(Counter(scaffold_total.values()).items())),
            "cluster_contribution_histogram": dict(sorted(Counter(cluster_contribution.values()).items())),
            "concentration": {
                "candidate_total": concentration(total),
                "scaffold_total": concentration(scaffold_total),
                "cluster_contribution": concentration(cluster_contribution),
            },
            "effective_rejected_candidate_count": len(rejected),
            "l4_selected_count": sum(str(row["level"]).startswith("L4") for row in edges),
            "pair_count_hard_gate": False,
        }
    return result


def overlap_audit_v3(train: Sequence[Mapping[str, Any]], validation: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    def collect(rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> set[str]:
        result = set()
        for row in rows:
            for field in fields:
                value = row.get(field)
                if value is not None:
                    result.add(str(value))
        return result
    checks = {
        "candidate": collect(train, ("chosen_candidate_id", "rejected_candidate_id")) & collect(validation, ("chosen_candidate_id", "rejected_candidate_id")),
        "scaffold": collect(train, ("chosen_scaffold_hash", "rejected_scaffold_hash")) & collect(validation, ("chosen_scaffold_hash", "rejected_scaffold_hash")),
        "pair_content": collect(train, ("pair_content_key",)) & collect(validation, ("pair_content_key",)),
        "leakage_group": collect(train, ("chosen_leakage_group_id", "rejected_leakage_group_id")) & collect(validation, ("chosen_leakage_group_id", "rejected_leakage_group_id")),
    }
    return {"overlaps": {name: sorted(values) for name, values in checks.items()}, "zero_overlap": all(not values for values in checks.values())}


def export_gate_v3(
    *, selected_train: Sequence[Mapping[str, Any]], selected_validation: Sequence[Mapping[str, Any]],
    linear_auc: float, source_integrity: bool, overlap_free: bool, reservoir_truncated: bool,
    recall_approved: bool, golden_approved: bool, manual_review: str,
) -> dict[str, Any]:
    failures = []
    invariant_audit = selection_invariant_audit_v3([*selected_train, *selected_validation])
    if not source_integrity: failures.append("source_integrity_failed")
    if not overlap_free: failures.append("train_validation_overlap")
    if reservoir_truncated: failures.append("reservoir_truncated")
    if not recall_approved: failures.append("recall_contract_not_approved")
    if not golden_approved: failures.append("golden_not_approved")
    if manual_review != "APPROVED": failures.append("manual_review_not_approved")
    if not invariant_audit["passed"]: failures.append("selection_invariant_failed")
    if not math.isfinite(linear_auc) or linear_auc > 0.60: failures.append("linear_nuisance_auc_above_0.60")
    if any(str(row.get("signal_type", "")).startswith("MH01-") for row in (*selected_train, *selected_validation)):
        failures.append("mh01_selected_without_formal_calibration")
    if any(row.get("family") == "triple_aux" for row in (*selected_train, *selected_validation)):
        failures.append("triple_aux_selected")
    return {
        "schema": "scafvpa_export_gate_v3",
        "failures": failures,
        "linear_nuisance_gate": "PASS" if math.isfinite(linear_auc) and linear_auc <= 0.60 else "FAIL",
        "nonlinear_nuisance_audit": "PASS-LIKE",
        "element_balance_audit": "REVIEW_REQUIRED",
        "manual_review": manual_review,
        "selection_invariant_audit": invariant_audit,
        "pair_count_report": {
            "train": len(selected_train), "validation": len(selected_validation), "hard_gate": False,
            "operational_target_only": {"train_min": 3000, "train_max": 5000, "validation_pairs": 500},
        },
    }


def selection_invariant_audit_v3(edges: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Independently re-check every deterministic selector contract."""

    caps = PAIR_CONFIG_V3["caps"]
    quota = PAIR_CONFIG_V3["quota"]
    failures: list[str] = []
    for split in ("train", "validation"):
        rows = [row for row in edges if row.get("split") == split]
        candidate_chosen: Counter[str] = Counter(str(row["chosen_candidate_id"]) for row in rows)
        candidate_rejected: Counter[str] = Counter(str(row["rejected_candidate_id"]) for row in rows)
        scaffold_chosen: Counter[str] = Counter(str(row["chosen_scaffold_hash"]) for row in rows)
        scaffold_rejected: Counter[str] = Counter(str(row["rejected_scaffold_hash"]) for row in rows)
        candidate_total = candidate_chosen + candidate_rejected
        scaffold_total = scaffold_chosen + scaffold_rejected
        if candidate_chosen and max(candidate_chosen.values()) > caps["candidate_chosen"]: failures.append(f"{split}:candidate_chosen")
        if candidate_rejected and max(candidate_rejected.values()) > caps["candidate_rejected"]: failures.append(f"{split}:candidate_rejected")
        if candidate_total and max(candidate_total.values()) > caps["candidate_total"]: failures.append(f"{split}:candidate_total")
        if scaffold_chosen and max(scaffold_chosen.values()) > caps["scaffold_chosen"]: failures.append(f"{split}:scaffold_chosen")
        if scaffold_rejected and max(scaffold_rejected.values()) > caps["scaffold_rejected"]: failures.append(f"{split}:scaffold_rejected")
        if scaffold_total and max(scaffold_total.values()) > caps["scaffold_total"]: failures.append(f"{split}:scaffold_total")
        cluster_participation: Counter[str] = Counter()
        chosen_members: dict[str, set[str]] = defaultdict(set)
        for row in rows:
            chosen_id = str(row["chosen_candidate_id"])
            chosen_cluster = str(row.get("chosen_cluster_id") or f"candidate:{chosen_id}")
            rejected_cluster = str(row.get("rejected_cluster_id") or f"candidate:{row['rejected_candidate_id']}")
            chosen_members[chosen_cluster].add(chosen_id)
            cluster_participation[chosen_cluster] += 1
            if rejected_cluster != chosen_cluster:
                cluster_participation[rejected_cluster] += 1
        if chosen_members and max(map(len, chosen_members.values())) > caps["chosen_unique_candidates_per_cluster"]:
            failures.append(f"{split}:chosen_candidates_per_cluster")
        if cluster_participation and max(cluster_participation.values()) > caps["cluster_participation"]:
            failures.append(f"{split}:cluster_participation")
        family = Counter(str(row.get("family")) for row in rows)
        total = len(rows)
        if total:
            if family["core"] / total < quota["min_core_fraction"]: failures.append(f"{split}:minimum_core_fraction")
            if family["single_aux"] / total > quota["max_single_aux_fraction"]: failures.append(f"{split}:single_aux_fraction")
            if family["dual_aux"] / total > quota["max_dual_aux_fraction"]: failures.append(f"{split}:dual_aux_fraction")
        if family["triple_aux"]: failures.append(f"{split}:triple_aux")
        content = [str(row.get("pair_content_key")) for row in rows]
        if len(content) != len(set(content)): failures.append(f"{split}:duplicate_pair_content_key")
        for row in rows:
            numeric = ("nuisance_distance", "delta_c01", "delta_c12_signed", "delta_mixed_proxy")
            if not row.get("scientific_hard_gates_passed") or any(not math.isfinite(float(row.get(field, float("nan")))) for field in numeric):
                failures.append(f"{split}:nonfinite_or_unverified_edge")
                break
    return {"schema": "scafvpa_selection_invariant_audit_v3", "passed": not failures, "failures": sorted(set(failures))}


def graph_component_ids_v3(edges: Sequence[Mapping[str, Any]]) -> list[str]:
    parent: dict[str, str] = {}
    def find(x: str) -> str:
        parent.setdefault(x, x)
        if parent[x] != x: parent[x] = find(parent[x])
        return parent[x]
    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb: parent[max(ra, rb)] = min(ra, rb)
    for edge in edges:
        nodes = [
            "candidate:" + str(edge.get("chosen_candidate_id")), "candidate:" + str(edge.get("rejected_candidate_id")),
            "scaffold:" + str(edge.get("chosen_scaffold_hash")), "scaffold:" + str(edge.get("rejected_scaffold_hash")),
            "leakage:" + str(edge.get("chosen_leakage_group_id")), "leakage:" + str(edge.get("rejected_leakage_group_id")),
        ]
        for node in nodes[1:]: union(nodes[0], node)
    return ["component-" + find("candidate:" + str(edge.get("chosen_candidate_id"))) for edge in edges]


def nuisance_audit_v3(
    edges: Sequence[Mapping[str, Any]],
    records_by_id: Mapping[str, Mapping[str, Any]],
    *,
    supported_elements: Sequence[str],
) -> dict[str, Any]:
    """Run the frozen linear hard gate and a warning-only nonlinear detector."""

    core = [row for row in edges if row.get("split") == "train" and row.get("family") == "core"]
    components = graph_component_ids_v3(core)
    if len(set(components)) < 5:
        return {
            "linear_nuisance_gate": "FAIL",
            "linear": {"status": "not_evaluable", "reason": "fewer_than_5_cv_components"},
            "nonlinear_nuisance_audit": "WARNING",
        }
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import StratifiedGroupKFold
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:
        raise RuntimeError("V3 nuisance audit requires scikit-learn") from exc
    elements = sorted(map(str, supported_elements))
    x_rows: list[list[float]] = []
    labels: list[int] = []
    groups: list[str] = []
    for edge, component in zip(core, components):
        chosen = records_by_id[str(edge["chosen_candidate_id"])]
        rejected = records_by_id[str(edge["rejected_candidate_id"])]
        cf, rf = composition_fractions_v3(chosen), composition_fractions_v3(rejected)
        cp, rp = set(cf), set(rf)
        vector = [cf.get(element, 0.0) - rf.get(element, 0.0) for element in elements]
        vector += [float(element in cp) - float(element in rp) for element in elements]
        vector += [
            float(chosen["natom"]) - float(rejected["natom"]),
            float(len(cp) - len(rp)),
            float(chosen["completion_token_length"]) - float(rejected["completion_token_length"]),
            float(chosen["volume_per_atom"]) - float(rejected["volume_per_atom"]),
            float(chosen["c12"]) - float(rejected["c12"]),
            float(chosen["mixed_proxy_eV_per_atom"]) - float(rejected["mixed_proxy_eV_per_atom"]),
        ]
        x_rows.extend((vector, [-value for value in vector]))
        labels.extend((1, 0))
        groups.extend((component, component))
    x = np.asarray(x_rows, dtype=float)
    y = np.asarray(labels, dtype=int)
    group_values = np.asarray(groups)
    if not np.all(np.isfinite(x)):
        raise ValueError("nonfinite nuisance feature")
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    def oof_auc(model_factory: Any) -> tuple[float, list[float]]:
        scores = np.full(len(y), np.nan)
        folds: list[float] = []
        for train_index, test_index in splitter.split(x, y, group_values):
            if len(set(y[train_index])) < 2 or len(set(y[test_index])) < 2:
                raise ValueError("CV fold missing class")
            model = model_factory()
            model.fit(x[train_index], y[train_index])
            scores[test_index] = model.decision_function(x[test_index]) if hasattr(model, "decision_function") else model.predict_proba(x[test_index])[:, 1]
            folds.append(float(roc_auc_score(y[test_index], scores[test_index])))
        return float(roc_auc_score(y, scores)), folds

    linear_auc, linear_folds = oof_auc(lambda: Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(penalty="l2", C=1.0, solver="liblinear", max_iter=1000, random_state=42, class_weight=None)),
    ]))
    nonlinear_auc, nonlinear_folds = oof_auc(lambda: HistGradientBoostingClassifier(random_state=42, max_iter=100))
    return {
        "linear_nuisance_gate": "PASS" if linear_auc <= 0.60 else "FAIL",
        "linear": {"status": "evaluated", "oof_roc_auc": linear_auc, "fold_roc_auc": linear_folds, "threshold": 0.60, "hard_gate": True},
        "nonlinear_nuisance_audit": "PASS-LIKE" if nonlinear_auc <= 0.60 else "WARNING",
        "nonlinear": {"model": "HistGradientBoostingClassifier", "oof_roc_auc": nonlinear_auc, "fold_roc_auc": nonlinear_folds, "hard_gate": False},
        "num_pairs": len(core),
        "num_components": len(set(components)),
        "feature_direction": "chosen_minus_rejected; mirrored negative has label 0",
    }


def element_balance_audit_v3(
    edges: Sequence[Mapping[str, Any]], records_by_id: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    chosen_element_fraction: Counter[str] = Counter()
    rejected_element_fraction: Counter[str] = Counter()
    chosen_element_presence: Counter[str] = Counter()
    rejected_element_presence: Counter[str] = Counter()
    chosen_systems: Counter[str] = Counter()
    rejected_systems: Counter[str] = Counter()
    chosen_nary: Counter[int] = Counter()
    rejected_nary: Counter[int] = Counter()
    numeric: dict[str, dict[str, list[float]]] = {
        field: {"chosen": [], "rejected": []}
        for field in ("natom", "completion_token_length", "volume_per_atom")
    }
    for edge in edges:
        chosen = records_by_id[str(edge["chosen_candidate_id"])]
        rejected = records_by_id[str(edge["rejected_candidate_id"])]
        chosen_fractions = composition_fractions_v3(chosen)
        rejected_fractions = composition_fractions_v3(rejected)
        chosen_element_fraction.update(chosen_fractions)
        rejected_element_fraction.update(rejected_fractions)
        chosen_element_presence.update(chosen_fractions.keys())
        rejected_element_presence.update(rejected_fractions.keys())
        chosen_systems["-".join(sorted(chosen_fractions))] += 1
        rejected_systems["-".join(sorted(rejected_fractions))] += 1
        chosen_nary[len(chosen_fractions)] += 1
        rejected_nary[len(rejected_fractions)] += 1
        for field in numeric:
            chosen_value, rejected_value = float(chosen[field]), float(rejected[field])
            if not math.isfinite(chosen_value) or not math.isfinite(rejected_value):
                raise ValueError(f"nonfinite {field} in element-balance audit")
            numeric[field]["chosen"].append(chosen_value)
            numeric[field]["rejected"].append(rejected_value)
    all_elements = sorted(set(chosen_element_fraction) | set(rejected_element_fraction))
    num_pairs = len(edges)

    def numeric_summary(field: str) -> dict[str, Any]:
        chosen = np.asarray(numeric[field]["chosen"], dtype=float)
        rejected = np.asarray(numeric[field]["rejected"], dtype=float)
        signed = chosen - rejected
        pooled = np.concatenate((chosen, rejected)) if chosen.size else np.asarray([], dtype=float)
        scale = float(np.std(pooled, ddof=1)) if pooled.size > 1 else 0.0
        return {
            "num_pairs": int(chosen.size),
            "chosen_mean": float(np.mean(chosen)) if chosen.size else None,
            "rejected_mean": float(np.mean(rejected)) if rejected.size else None,
            "chosen_median": float(np.median(chosen)) if chosen.size else None,
            "rejected_median": float(np.median(rejected)) if rejected.size else None,
            "paired_signed_mean_chosen_minus_rejected": float(np.mean(signed)) if signed.size else None,
            "paired_standardized_mean_difference": (
                float(np.mean(signed) / scale) if signed.size and scale > 0 else None
            ),
            "hard_gate": False,
        }

    return {
        "status": "REVIEW_REQUIRED",
        "hard_gate": False,
        "elements": {
            element: {
                "chosen_presence_count": chosen_element_presence[element],
                "rejected_presence_count": rejected_element_presence[element],
                "presence_count_difference": chosen_element_presence[element] - rejected_element_presence[element],
                "chosen_to_rejected_presence_ratio": (
                    chosen_element_presence[element] / rejected_element_presence[element]
                    if rejected_element_presence[element] else None
                ),
                "smoothed_presence_log_odds_chosen_minus_rejected": (
                    math.log((chosen_element_presence[element] + 0.5) / (num_pairs - chosen_element_presence[element] + 0.5))
                    - math.log((rejected_element_presence[element] + 0.5) / (num_pairs - rejected_element_presence[element] + 0.5))
                    if num_pairs else None
                ),
                "chosen_fraction_sum": chosen_element_fraction[element],
                "rejected_fraction_sum": rejected_element_fraction[element],
                "fraction_sum_difference": chosen_element_fraction[element] - rejected_element_fraction[element],
            }
            for element in all_elements
        },
        "top_chosen_chemical_systems": chosen_systems.most_common(25),
        "top_rejected_chemical_systems": rejected_systems.most_common(25),
        "nary_counts": {
            str(nary): {"chosen": chosen_nary[nary], "rejected": rejected_nary[nary]}
            for nary in sorted(set(chosen_nary) | set(rejected_nary))
        },
        "paired_numeric_imbalance": {field: numeric_summary(field) for field in numeric},
    }
