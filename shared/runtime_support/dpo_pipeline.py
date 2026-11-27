"""ScafVPA 三组 DPO 数据准备的统一命令行入口。"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from shared.runtime_support.dpo_candidate_io import SCHEMA_CANDIDATE_MANIFEST, build_candidate_id, file_fingerprint, read_json, read_jsonl, stable_json_sha256, write_csv_atomic, write_json_atomic, write_jsonl_atomic
from shared.llm_sampling.dpo_tokenizer_contract import load_scafvpa_tokenizer
from shared.repair_metrics.dpo_structure_metrics import combined_c_metric, fit_p95, fit_pair_thresholds, raw_structure_difference
from shared.runtime_support.scafvpa_64bin_contract import BASE_MODEL, CODE_ROOT as CONTRACT_CODE_ROOT, MATERIALIZATION_ROOT, SCAFFOLD_ROOT, SFT_META, TOKENIZER_PATH


CODE_ROOT = CONTRACT_CODE_ROOT
PYTHON_BIN = Path("/yourpath")
MP20_STRUCTURES = SCAFFOLD_ROOT / "mp20_standardized_train.jsonl"
HULL_PATH = Path("/yourpath")

CHGNET_ROOT = MATERIALIZATION_ROOT / "chgnet"
METRICS_ROOT = MATERIALIZATION_ROOT / "metrics"
PREFERENCE_ROOT = MATERIALIZATION_ROOT / "preference_data"
EXP_ROOT = MATERIALIZATION_ROOT / "dpo"

LOG_CHGNET_ROOT = MATERIALIZATION_ROOT / "logs" / "chgnet"
LOG_METRICS_ROOT = MATERIALIZATION_ROOT / "logs" / "metrics"
LOG_PREFERENCE_ROOT = MATERIALIZATION_ROOT / "logs" / "preference_data"


@dataclass(frozen=True)
class ExperimentConfig:
    key: str
    upstream_root: Path
    decode_mode: str
    constraint_top_k: int | None
    temperature: float = 0.7

    def artifacts(self) -> dict[str, Path]:
        label = f"T{self.temperature:g}"
        return {
            "raw": self.upstream_root / "1_raw_sample" / label / "raw_generations.jsonl",
            "raw_meta": self.upstream_root / "1_raw_sample" / label / "raw_generation_metadata.json",
            "funnel_all": self.upstream_root / "2_eval_funnel" / label / "funnel_all_records.jsonl",
            "funnel_success": self.upstream_root / "2_eval_funnel" / label / "funnel_successes.jsonl",
            "funnel_metrics": self.upstream_root / "2_eval_funnel" / label / "funnel_metrics.json",
            "stage2_data": self.upstream_root / "2_eval_funnel" / label / "stage2_data_dicts.pt",
            "refined": self.upstream_root / "3_run_stage2" / label / "refined_structures.jsonl",
            "stage2_diffusion": self.upstream_root / "3_run_stage2" / label / "stage2_diffusion.pt",
            "stage2_metrics": self.upstream_root / "3_run_stage2" / label / "stage2_metrics.json",
        }


EXPERIMENTS = {
    "origin_D7": ExperimentConfig(
        "origin_D7",
        Path("/yourpath"),
        "d7",
        None,
    ),
    "g2_v4_k64": ExperimentConfig(
        "g2_v4_k64",
        Path("/yourpath"),
        "dynamic-v4",
        64,
    ),
    "g2_v4_k512": ExperimentConfig(
        "g2_v4_k512",
        Path("/yourpath"),
        "dynamic-v4",
        512,
    ),
}


def experiment_config(key: str) -> ExperimentConfig:
    try:
        return EXPERIMENTS[key]
    except KeyError as exc:
        raise ValueError(f"未知实验键：{key}；允许值：{', '.join(EXPERIMENTS)}") from exc


def output_paths(key: str) -> dict[str, Path]:
    experiment_config(key)
    return {
        "chgnet": CHGNET_ROOT / key,
        "metrics": METRICS_ROOT / key,
        "preference": PREFERENCE_ROOT / key,
        "dpo": EXP_ROOT / key,
        "log_chgnet": LOG_CHGNET_ROOT / key,
        "log_metrics": LOG_METRICS_ROOT / key,
        "log_preference": LOG_PREFERENCE_ROOT / key,
    }


def require_paths(paths: Mapping[str, Path]) -> None:
    missing = [(name, path) for name, path in paths.items() if not path.exists()]
    if missing:
        detail = "\n".join(f"- {name}: {path}" for name, path in missing)
        raise FileNotFoundError(f"一次性检查发现以下必需输入缺失：\n{detail}")


def _torch_load(path: Path) -> Any:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("读取 Stage-2 PT 产物需要 torch；请在服务器 CrysLLMGen 环境运行") from exc
    return torch.load(path, map_location="cpu", weights_only=False)


def _jsonable(value: Any) -> Any:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def _stage2_structure(row: Mapping[str, Any]) -> Any:
    from pymatgen.core import Element, Lattice, Structure

    atomic_numbers = [int(item) for item in _jsonable(row["a_type"])]
    coords = _jsonable(row["x_coord"])
    lengths = _jsonable(row["length"])
    angles = _jsonable(row["angle"])
    if len(lengths) == 1 and isinstance(lengths[0], list):
        lengths = lengths[0]
    if len(angles) == 1 and isinstance(angles[0], list):
        angles = angles[0]
    lattice = Lattice.from_parameters(*map(float, lengths), *map(float, angles))
    return Structure(lattice, [Element.from_Z(z) for z in atomic_numbers], coords, coords_are_cartesian=False)


def _refined_structure(row: Mapping[str, Any]) -> Any:
    from pymatgen.core import Element, Lattice, Structure

    lattice = Lattice.from_parameters(
        *map(float, row["lengths"]),
        *map(float, row["angles"]),
    )
    return Structure(
        lattice,
        [Element.from_Z(int(z)) for z in row["atom_types"]],
        row["frac_coords"],
        coords_are_cartesian=False,
    )


def _crosscheck_stage2_payload(
    stage2_rows: list[Mapping[str, Any]],
    refined_by_key: Mapping[tuple[str, int], Mapping[str, Any]],
    payload: Mapping[str, Any],
) -> None:
    """交叉检查 PT 中 coarse/refined flattened arrays 与两个权威来源。"""

    sample_ids = [str(row["sample_id"]) for row in stage2_rows]
    if [str(item) for item in payload.get("sample_ids", [])] != sample_ids:
        raise ValueError("stage2_data_dicts.pt 与 stage2_diffusion.pt 的 sample_ids/顺序不一致")
    starts = list(map(int, payload.get("atom_starts", [])))
    ends = list(map(int, payload.get("atom_ends", [])))
    if len(starts) != len(stage2_rows) or len(ends) != len(stage2_rows):
        raise ValueError("stage2_diffusion.pt 的 atom slice 数量不一致")
    coarse_frac = np.asarray(_jsonable(payload["coarse_frac_coords"]), dtype=np.float64)
    coarse_lengths = np.asarray(_jsonable(payload["coarse_lengths"]), dtype=np.float64)
    coarse_angles = np.asarray(_jsonable(payload["coarse_angles"]), dtype=np.float64)
    for index, row in enumerate(stage2_rows):
        start, end = starts[index], ends[index]
        if start < 0 or end < start or (index and start != ends[index - 1]):
            raise ValueError("stage2_diffusion.pt 的 atom slice 不连续")
        expected_frac = np.asarray(_jsonable(row["x_coord"]), dtype=np.float64)
        if not np.allclose(coarse_frac[start:end], expected_frac, atol=1e-8, rtol=0):
            raise ValueError(f"S0 coarse fractional coordinates 交叉检查失败：{sample_ids[index]}")
        lengths = np.asarray(_jsonable(row["length"]), dtype=np.float64).reshape(-1, 3)[0]
        angles = np.asarray(_jsonable(row["angle"]), dtype=np.float64).reshape(-1, 3)[0]
        if not np.allclose(coarse_lengths[index], lengths, atol=1e-8, rtol=0) or not np.allclose(coarse_angles[index], angles, atol=1e-8, rtol=0):
            raise ValueError(f"S0 coarse lattice 交叉检查失败：{sample_ids[index]}")
    if ends and ends[-1] != len(coarse_frac):
        raise ValueError("S0 coarse atom slice 总长度不守恒")
    eval_ids = list(map(int, payload.get("eval_ids", [])))
    refined_frac_all = _jsonable(payload.get("refined_frac_coords", []))
    refined_types_all = _jsonable(payload.get("atom_types", []))
    refined_nums_all = _jsonable(payload.get("num_atoms", []))
    refined_lengths_all = _jsonable(payload.get("refined_lengths", []))
    refined_angles_all = _jsonable(payload.get("refined_angles", []))
    for eval_position, eval_id in enumerate(eval_ids):
        frac_flat = np.asarray(refined_frac_all[eval_position], dtype=np.float64)
        types_flat = np.asarray(refined_types_all[eval_position], dtype=np.int64)
        nums = list(map(int, refined_nums_all[eval_position]))
        if len(nums) != len(stage2_rows) or sum(nums) != len(frac_flat) or len(types_flat) != len(frac_flat):
            raise ValueError(f"S1 eval-{eval_id} flattened atom 数量不守恒")
        cursor = 0
        for index, sample_id in enumerate(sample_ids):
            row = refined_by_key.get((sample_id, eval_id))
            if row is None:
                raise ValueError(f"S1 权威 JSONL 缺少 {sample_id}/eval-{eval_id}")
            end = cursor + nums[index]
            if int(row["natom"]) != nums[index]:
                raise ValueError(f"S1 natom 交叉检查失败：{sample_id}/eval-{eval_id}")
            if not np.allclose(frac_flat[cursor:end], np.asarray(row["frac_coords"], dtype=np.float64), atol=1e-8, rtol=0):
                raise ValueError(f"S1 fractional coordinates 交叉检查失败：{sample_id}/eval-{eval_id}")
            if not np.array_equal(types_flat[cursor:end], np.asarray(row["atom_types"], dtype=np.int64)):
                raise ValueError(f"S1 atom types 交叉检查失败：{sample_id}/eval-{eval_id}")
            if not np.allclose(refined_lengths_all[eval_position][index], row["lengths"], atol=1e-8, rtol=0):
                raise ValueError(f"S1 lengths 交叉检查失败：{sample_id}/eval-{eval_id}")
            if not np.allclose(refined_angles_all[eval_position][index], row["angles"], atol=1e-8, rtol=0):
                raise ValueError(f"S1 angles 交叉检查失败：{sample_id}/eval-{eval_id}")
            cursor = end


def prepare_candidates(key: str, *, output_dir: Path | None = None) -> dict[str, Any]:
    """连接 raw/funnel/S0/S1，写出覆盖原始总分母的候选 manifest。"""

    from shared.physical_relaxation.dpo_chgnet_relax import compact_structure

    config = experiment_config(key)
    artifacts = config.artifacts()
    require_paths({**artifacts, "sft_meta": SFT_META, "tokenizer": TOKENIZER_PATH})
    output = output_dir or output_paths(key)["metrics"]
    output.mkdir(parents=True, exist_ok=True)
    raw_rows = list(read_jsonl(artifacts["raw"]))
    funnel_all_rows = list(read_jsonl(artifacts["funnel_all"]))
    funnel_success_rows = list(read_jsonl(artifacts["funnel_success"]))
    funnel_all = {str(row["sample_id"]): row for row in funnel_all_rows}
    funnel_success = {str(row["sample_id"]): row for row in funnel_success_rows}
    if len(funnel_all) != len(funnel_all_rows) or len(funnel_success) != len(funnel_success_rows):
        raise ValueError("funnel JSONL 中 sample_id 重复")
    refined_rows = list(read_jsonl(artifacts["refined"]))
    refined_by_key = {(str(row["sample_id"]), int(row["eval_id"])): row for row in refined_rows}
    if len(refined_by_key) != len(refined_rows):
        raise ValueError("refined_structures.jsonl 中 sample_id/eval_id 重复")
    stage2_payload = _torch_load(artifacts["stage2_data"])
    stage2_rows = list(stage2_payload["records"])
    stage2_by_sample = {str(row["sample_id"]): row for row in stage2_rows}
    if len(stage2_by_sample) != len(stage2_rows):
        raise ValueError("stage2_data_dicts.pt 中 sample_id 重复")
    diffusion_payload = _torch_load(artifacts["stage2_diffusion"])
    _crosscheck_stage2_payload(stage2_rows, refined_by_key, diffusion_payload)
    meta = read_json(SFT_META)
    prompt = meta["prompt"]
    import hashlib
    if hashlib.sha256(prompt.encode()).hexdigest() != meta.get("prompt_sha256"):
        raise ValueError("SFT meta prompt 文本与 prompt_sha256 不一致")
    tokenizer, tokenizer_audit = load_scafvpa_tokenizer(
        TOKENIZER_PATH,
        padding_side="right",
        meta=meta,
    )
    manifest = []
    c01_rows = []
    seen = set()
    for raw in raw_rows:
        sample_id = str(raw["sample_id"])
        eval_ids = sorted(eval_id for sid, eval_id in refined_by_key if sid == sample_id) or [0]
        for eval_id in eval_ids:
            candidate_id = build_candidate_id(key, sample_id, eval_id)
            if candidate_id in seen:
                raise ValueError(f"重复 candidate_id：{candidate_id}")
            seen.add(candidate_id)
            funnel = funnel_all.get(sample_id, {})
            success = funnel_success.get(sample_id)
            refined = refined_by_key.get((sample_id, eval_id))
            row = {
                "schema_version": SCHEMA_CANDIDATE_MANIFEST,
                "candidate_id": candidate_id,
                "experiment": key,
                "sample_id": sample_id,
                "eval_id": eval_id,
                "prompt": prompt,
                "raw_generation": raw.get("raw_generation"),
                "canonicalized_scaffold": success.get("canonicalized_scaffold") if success else None,
                "completion_token_length": (
                    len(tokenizer(success["canonicalized_scaffold"], add_special_tokens=False)["input_ids"])
                    if success and success.get("canonicalized_scaffold")
                    else None
                ),
                "scaffold_sha256": (
                    hashlib.sha256(success["canonicalized_scaffold"].encode()).hexdigest()
                    if success and success.get("canonicalized_scaffold")
                    else None
                ),
                "s0_available": False,
                "s1_available": False,
                "s1_geometry_valid": False,
                "failure_code": funnel.get("failure_type"),
                "terminal_stage": funnel.get("failed_stage"),
            }
            if success and sample_id in stage2_by_sample and refined is not None:
                try:
                    s0 = _stage2_structure(stage2_by_sample[sample_id])
                    s1 = _refined_structure(refined)
                    s0_dict = compact_structure(s0)
                    s1_dict = compact_structure(s1)
                    raw_metric = raw_structure_difference(s0, s1, allow_same_element_assignment=False)
                    validity = refined.get("validity") or {}
                    min_distance = validity.get("min_pair_distance")
                    geometry_valid = bool(
                        validity.get("runtime_validity_gate_pass")
                        and min_distance is not None
                        and float(min_distance) >= 0.5
                    )
                    row.update(
                        {
                            "s0_available": True,
                            "s1_available": True,
                            "s1_geometry_valid": geometry_valid,
                            "s1_min_periodic_distance_A": min_distance,
                            "s0_structure": s0_dict["pymatgen_structure"],
                            "s1_structure": s1_dict["pymatgen_structure"],
                            "natom": len(s1),
                            "composition": s1.composition.as_dict(),
                            "reduced_formula": s1.composition.reduced_formula,
                            "chemical_system": "-".join(sorted(str(element) for element in s1.composition.elements)),
                            "volume_per_atom": s1.volume / len(s1),
                            "c01_raw": raw_metric,
                            "failure_code": None if geometry_valid else "s1_min_distance_failure",
                            "terminal_stage": None if geometry_valid else "s1_geometry_gate",
                        }
                    )
                    c01_rows.append({"candidate_id": candidate_id, **raw_metric})
                except Exception as exc:
                    row.update(
                        {
                            "contract_failure": True,
                            "failure_code": "stage_contract_failure",
                            "terminal_stage": "prepare_candidates",
                            "error": str(exc),
                        }
                    )
            manifest.append(row)
    if len(raw_rows) != len(funnel_all):
        raise ValueError(f"raw 与 funnel_all 分母不一致：{len(raw_rows)} != {len(funnel_all)}")
    manifest.sort(key=lambda row: row["candidate_id"])
    write_jsonl_atomic(output / "candidate_manifest_all.jsonl", manifest)
    write_jsonl_atomic(output / "s0_structures.jsonl", [{"candidate_id": row["candidate_id"], "structure": row.get("s0_structure")} for row in manifest if row.get("s0_available")])
    write_jsonl_atomic(output / "s1_structures.jsonl", [{"candidate_id": row["candidate_id"], "structure": row.get("s1_structure")} for row in manifest if row.get("s1_available")])
    write_jsonl_atomic(output / "c01_raw_metrics.jsonl", c01_rows)
    summary = {
        "experiment": key,
        "num_raw_generation": len(raw_rows),
        "num_candidate_rows": len(manifest),
        "num_s1_available": sum(bool(row["s1_available"]) for row in manifest),
        "num_s1_geometry_valid": sum(bool(row["s1_geometry_valid"]) for row in manifest),
        "inputs": {name: file_fingerprint(path) for name, path in artifacts.items()},
        "tokenizer_contract": tokenizer_audit,
    }
    write_json_atomic(output / "prepare_candidates_summary.json", summary)
    write_json_atomic(
        output / "prepare_config.resolved.json",
        {
            "experiment": key,
            "temperature": config.temperature,
            "decode_mode": config.decode_mode,
            "constraint_top_k": config.constraint_top_k,
        },
    )
    write_json_atomic(
        output / "_PREPARE_SUCCESS.json",
        {"status": "success", "num_raw_generation": len(raw_rows), "num_candidate_rows": len(manifest)},
    )
    return summary


def finalize_metrics(key: str, *, metrics_dir: Path | None = None, chgnet_dir: Path | None = None) -> dict[str, Any]:
    """合并 CHGNet、C12、proxy E_hull、novelty、聚类、切分和冻结尺度。"""

    from shared.rtmp_preference_mining.dpo_evaluation import apply_group_splits, cluster_structures, eligibility_tier, load_trusted_phase_diagram, novelty_against_mp20, proxy_e_hull, stability_tier
    from pymatgen.core import Structure

    metrics = metrics_dir or output_paths(key)["metrics"]
    chgnet = chgnet_dir or output_paths(key)["chgnet"]
    index_path = METRICS_ROOT / "_shared" / "mp20_structure_index.sqlite"
    require_paths(
        {
            "candidate_manifest": metrics / "candidate_manifest_all.jsonl",
            "chgnet_records": chgnet / "chgnet_relax_records_all.jsonl",
            "mp20_index": index_path,
            "hull": HULL_PATH,
        }
    )
    rows = [dict(row) for row in read_jsonl(metrics / "candidate_manifest_all.jsonl")]
    relax = {str(row["candidate_id"]): row for row in read_jsonl(chgnet / "chgnet_relax_records_all.jsonl")}
    diagram, hull_info = load_trusted_phase_diagram(HULL_PATH)
    c12_rows, ehull_rows = [], []
    for row in rows:
        result = relax.get(str(row["candidate_id"]))
        if not result:
            row.update({"relax_success": False, "runtime_success": False})
            continue
        row.update(
            {
                "relax_success": bool(result.get("relax_success")),
                "runtime_success": bool(result.get("runtime_success")),
                "optimizer_converged": bool(result.get("optimizer_converged")),
                "max_force_eV_per_A": result.get("max_force_eV_per_A"),
                "s2_structure": (result.get("s2_structure") or {}).get("pymatgen_structure"),
            }
        )
        if row.get("s1_structure") and row.get("s2_structure"):
            try:
                raw = raw_structure_difference(row["s1_structure"], row["s2_structure"], allow_same_element_assignment=True)
                row["c12_raw"] = raw
                c12_rows.append({"candidate_id": row["candidate_id"], **raw})
            except Exception as exc:
                row["contract_failure"] = True
                row["c12_error"] = str(exc)
        if row.get("s2_structure"):
            structure = Structure.from_dict(row["s2_structure"])
            try:
                values = proxy_e_hull(
                    energy_total_eV=float(result["final_energy_total_eV"]),
                    natom=len(structure),
                    composition=structure.composition,
                    phase_diagram=diagram,
                )
                row.update(values)
            except Exception as exc:
                row["proxy_e_hull_error"] = str(exc)
            novelty = novelty_against_mp20(structure, index_path)
            row.update(novelty)
            ehull_rows.append(
                {
                    "candidate_id": row["candidate_id"],
                    "relax_success": row["relax_success"],
                    "proxy_E_hull_eV_per_atom": row.get("proxy_E_hull_eV_per_atom"),
                    "error": row.get("proxy_e_hull_error"),
                }
            )
    cluster_input = [row for row in rows if row.get("relax_success") and row.get("s2_structure")]
    cluster_mapping, clusters = cluster_structures(cluster_input)
    for row in rows:
        row["s2_cluster_id"] = cluster_mapping.get(str(row["candidate_id"]))
        row["stability_tier"] = stability_tier(row.get("proxy_E_hull_eV_per_atom"), relax_success=bool(row.get("relax_success")))
        row["metrics_valid"] = bool(
            row.get("s1_geometry_valid")
            and row.get("relax_success")
            and row.get("c01_raw")
            and row.get("c12_raw")
            and row.get("proxy_E_hull_eV_per_atom") is not None
            and row.get("novelty_tier") in {"N0", "N1"}
        )
        if row["metrics_valid"]:
            # 先以非空占位建立 E0 和统一 group split；冻结尺度后立即覆盖为真实 C01/C12。
            row["c01"] = 0.0
            row["c12"] = 0.0
        row["eligibility_tier"] = eligibility_tier(row)
    rows = apply_group_splits(rows)
    train = [row for row in rows if row.get("analysis_split") == "train" and row.get("metrics_valid")]
    scales = {
        "x01": fit_p95([row["c01_raw"]["dX"] for row in train]),
        "g01": fit_p95([row["c01_raw"]["dG"] for row in train]),
        "x12": fit_p95([row["c12_raw"]["dX"] for row in train]),
        "g12": fit_p95([row["c12_raw"]["dG"] for row in train]),
    }
    for row in rows:
        if row.get("metrics_valid"):
            row["c01"] = combined_c_metric(row["c01_raw"], displacement_scale=scales["x01"], gram_scale=scales["g01"])
            row["c12"] = combined_c_metric(row["c12_raw"], displacement_scale=scales["x12"], gram_scale=scales["g12"])
    preference_train = [row for row in rows if row.get("preference_split") == "train" and row.get("eligibility_tier") == "E0"]
    thresholds = fit_pair_thresholds(
        [row["c01"] for row in preference_train],
        [row["c12"] for row in preference_train],
    )
    thresholds["tau01"] = float(np.percentile([row["c01"] for row in train], 25))
    write_jsonl_atomic(metrics / "c12_raw_metrics.jsonl", c12_rows)
    write_jsonl_atomic(metrics / "proxy_e_hull_metrics.jsonl", ehull_rows)
    write_jsonl_atomic(
        metrics / "novelty_matches.jsonl",
        [
            {
                "candidate_id": row["candidate_id"],
                "novelty_tier": row.get("novelty_tier"),
                "matched_reference_row_ids": row.get("matched_reference_row_ids", []),
                "error": row.get("error") if row.get("novelty_tier") == "NX" else None,
            }
            for row in rows
            if row.get("s2_structure")
        ],
    )
    write_jsonl_atomic(metrics / "s2_clusters.jsonl", clusters)
    write_jsonl_atomic(
        metrics / "split_manifest.jsonl",
        [
            {
                "candidate_id": row["candidate_id"],
                "leakage_group_id": row["leakage_group_id"],
                "group_split": row["group_split"],
                "analysis_split": row["analysis_split"],
                "preference_split": row["preference_split"],
            }
            for row in rows
        ],
    )
    write_json_atomic(metrics / "scale_and_thresholds.json", {"scales": scales, "thresholds": thresholds})
    write_json_atomic(metrics / "c01_scales.json", {"x01": scales["x01"], "g01": scales["g01"]})
    write_jsonl_atomic(metrics / "candidate_metrics_all.jsonl", rows)
    write_jsonl_atomic(metrics / "candidate_metrics_core.jsonl", [row for row in rows if row.get("eligibility_tier") == "E0"])
    columns = [
        "candidate_id", "experiment", "sample_id", "eval_id", "s1_available", "s1_geometry_valid",
        "relax_success", "eligibility_tier", "stability_tier", "novelty_tier", "c01", "c12",
        "proxy_E_hull_eV_per_atom", "s2_cluster_id", "group_split", "failure_code",
    ]
    write_csv_atomic(metrics / "candidate_metrics_all.csv", rows, columns)
    summary = {
        "experiment": key,
        "num_records": len(rows),
        "num_relax_success": sum(bool(row.get("relax_success")) for row in rows),
        "num_core": sum(row.get("eligibility_tier") == "E0" for row in rows),
        "num_clusters": len(clusters),
        "scales": scales,
        "thresholds": thresholds,
        "hull": hull_info,
    }
    write_json_atomic(metrics / "summary.json", summary)
    resolved_config = {
        "experiment": key,
        "matcher": {
            "ltol": 0.2,
            "stol": 0.3,
            "angle_tol": 5.0,
            "primitive_cell": True,
            "scale": True,
            "attempt_supercell": False,
        },
        "split": {"train_ratio": 0.9, "validation_ratio": 0.1, "seed": 42},
        "scales": scales,
        "thresholds": thresholds,
    }
    write_json_atomic(metrics / "config.resolved.json", resolved_config)
    write_json_atomic(
        metrics / "provenance.json",
        {
            "schema_version": "scafvpa_dpo_metrics_provenance_v1",
            "candidate_manifest": file_fingerprint(metrics / "candidate_manifest_all.jsonl"),
            "chgnet_records": file_fingerprint(chgnet / "chgnet_relax_records_all.jsonl"),
            "mp20_index": file_fingerprint(index_path),
            "hull": hull_info,
            "config_sha256": stable_json_sha256(resolved_config),
        },
    )
    write_json_atomic(
        metrics / "_SUCCESS.json",
        {"status": "success", "num_records": len(rows), "num_core": summary["num_core"], "config_sha256": stable_json_sha256(resolved_config)},
    )
    return summary


def command_preflight(args: argparse.Namespace) -> None:
    config = experiment_config(args.experiment)
    require_paths({**config.artifacts(), "sft_meta": SFT_META, "tokenizer": TOKENIZER_PATH, "mp20": MP20_STRUCTURES, "hull": HULL_PATH})
    print(json.dumps({"状态": "输入路径检查通过", "experiment": args.experiment}, ensure_ascii=False))


def command_prepare_index(args: argparse.Namespace) -> None:
    from shared.rtmp_preference_mining.dpo_evaluation import build_mp20_index
    output = Path(args.output or METRICS_ROOT / "_shared" / "mp20_structure_index.sqlite")
    manifest = build_mp20_index(Path(args.source or MP20_STRUCTURES), output)
    write_json_atomic(output.with_suffix(".manifest.json"), manifest)
    print(json.dumps(manifest, ensure_ascii=False))


def command_prepare(args: argparse.Namespace) -> None:
    print(json.dumps(prepare_candidates(args.experiment), ensure_ascii=False))


def command_relax(args: argparse.Namespace) -> None:
    from shared.physical_relaxation.dpo_chgnet_relax import run_relaxation
    paths = output_paths(args.experiment)
    records = [
        row for row in read_jsonl(paths["metrics"] / "candidate_manifest_all.jsonl")
        if row.get("s1_geometry_valid") and row.get("s1_structure")
    ]
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    result = run_relaxation(
        records,
        output_dir=paths["chgnet"],
        device="cuda",
        resume=args.resume,
        retry_failed=args.retry_failed,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
        summarize=not args.work_only,
    )
    print(json.dumps(result, ensure_ascii=False))


def command_summarize_chgnet(args: argparse.Namespace) -> None:
    from shared.physical_relaxation.dpo_chgnet_relax import summarize_relaxation
    paths = output_paths(args.experiment)
    records = [
        row for row in read_jsonl(paths["metrics"] / "candidate_manifest_all.jsonl")
        if row.get("s1_geometry_valid") and row.get("s1_structure")
    ]
    result = summarize_relaxation(paths["chgnet"], expected_candidate_ids=[row["candidate_id"] for row in records])
    print(json.dumps(result, ensure_ascii=False))


def command_finalize(args: argparse.Namespace) -> None:
    print(json.dumps(finalize_metrics(args.experiment), ensure_ascii=False))


def command_preferences(args: argparse.Namespace) -> None:
    from shared.rtmp_preference_mining.dpo_preference_builder import build_preference_outputs
    paths = output_paths(args.experiment)
    values = read_json(paths["metrics"] / "scale_and_thresholds.json")
    rows = list(read_jsonl(paths["metrics"] / "candidate_metrics_all.jsonl"))
    result = build_preference_outputs(
        rows,
        output_dir=paths["preference"],
        m01=float(values["thresholds"]["m01"]),
        eps12=float(values["thresholds"]["eps12"]),
    )
    print(json.dumps(result, ensure_ascii=False))


def command_status(args: argparse.Namespace) -> None:
    paths = output_paths(args.experiment)
    result = {name: {"path": str(path), "exists": path.exists()} for name, path in paths.items()}
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_analyze(args: argparse.Namespace) -> None:
    from shared.generation_evaluation.dpo_analysis import analyze
    print(json.dumps(analyze(Path(args.output_dir) if args.output_dir else EXP_ROOT / "comparison"), ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ScafVPA 三组 preference data 与 DPO 数据准备入口")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def experiment_parser(name: str, help_text: str, function: Any) -> argparse.ArgumentParser:
        child = subparsers.add_parser(name, help=help_text)
        child.add_argument("--experiment", required=True, choices=sorted(EXPERIMENTS), help="实验键")
        child.set_defaults(func=function)
        return child

    experiment_parser("preflight", "集中检查一组实验的全部上游输入", command_preflight)
    index = subparsers.add_parser("prepare-mp20-index", help="构建三组共享的 MP20 完整结构只读索引")
    index.add_argument("--source", help="MP20 标准化完整结构 JSONL；默认使用已确认路径")
    index.add_argument("--output", help="SQLite 输出路径；默认使用共享结果目录")
    index.set_defaults(func=command_prepare_index)
    experiment_parser("prepare-candidates", "构建全分母 manifest、S0/S1 和 C01 raw", command_prepare)
    relax = experiment_parser("relax-chgnet", "运行 CHGNet 0.3.0 严格弛豫", command_relax)
    relax.add_argument("--gpu", required=True, help="本进程可见 GPU 编号")
    relax.add_argument("--resume", action="store_true", help="复用输入和配置哈希完全一致的 work record")
    relax.add_argument("--retry-failed", action="store_true", help="在 resume 时重试历史失败候选")
    relax.add_argument("--num-shards", type=int, default=1, help="CHGNet 并行分片总数")
    relax.add_argument("--shard-index", type=int, default=0, help="当前 CHGNet 分片编号，从 0 开始")
    relax.add_argument("--work-only", action="store_true", help="只写本分片原子 work record，不生成正式汇总")
    experiment_parser("summarize-chgnet", "全部 GPU 分片完成后重建 CHGNet 正式汇总", command_summarize_chgnet)
    experiment_parser("finalize-metrics", "计算 C12、E_hull、novelty、聚类、切分和冻结尺度", command_finalize)
    experiment_parser("build-preferences", "构建本组 L1/L2/L3 preference data", command_preferences)
    experiment_parser("status", "显示一组实验的结果和日志目录状态", command_status)
    analysis = subparsers.add_parser("analyze", help="汇总三组候选、preference data 和 DPO 结果")
    analysis.add_argument("--output-dir", help="比较报告输出目录；默认使用 64bin_SFT/candidate_metrics/64bin_origin/dpo/comparison")
    analysis.set_defaults(func=command_analyze)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
