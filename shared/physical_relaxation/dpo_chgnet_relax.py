"""使用 CHGNet 0.3.0、FIRE 和 FrechetCellFilter 弛豫 S1 结构。"""

from __future__ import annotations

import math
import time
import traceback
from importlib import import_module
from pathlib import Path
from typing import Any, Iterable, Mapping

from shared.runtime_support.dpo_candidate_io import SCHEMA_CHGNET_RECORD, file_fingerprint, read_json, resume_record_matches, stable_json_sha256, write_csv_atomic, write_json_atomic, write_jsonl_atomic


CHGNET_WEIGHT_SHA256 = "d14ab7c0f093efe64b60a7bcd540bca10e74fb7f46c86108a079af60524659d1"
CHGNET_WEIGHT_BYTES = 4_863_221
DEFAULT_RELAX_CONFIG = {
    "model_version": "0.3.0",
    "optimizer": "FIRE",
    "cell_filter": "FrechetCellFilter",
    "relax_cell": True,
    "fmax_eV_per_A": 0.1,
    "steps": 500,
    "on_isolated_atoms": "error",
}


def compact_structure(structure: Any) -> dict[str, Any]:
    """同时保存 pymatgen 字典和便于直接分析的紧凑结构字段。"""

    lattice = structure.lattice
    return {
        "pymatgen_structure": structure.as_dict(),
        "species": [str(site.specie) for site in structure],
        "frac_coords": structure.frac_coords.tolist(),
        "lattice_matrix": lattice.matrix.tolist(),
        "abc": list(map(float, lattice.abc)),
        "angles": list(map(float, lattice.angles)),
        "composition": {str(key): float(value) for key, value in structure.composition.as_dict().items()},
        "formula_full": structure.composition.formula,
        "formula_reduced": structure.composition.reduced_formula,
        "natom": len(structure),
        "volume": float(structure.volume),
        "volume_per_atom": float(structure.volume / len(structure)),
    }


def strict_relax_success(
    *,
    runtime_success: bool,
    optimizer_converged: bool,
    max_force_eV_per_A: float | None,
    fmax_eV_per_A: float,
    natom_preserved: bool,
    composition_preserved: bool,
    final_structure_valid: bool,
    species_index_preserved: bool = True,
    finite_energy_and_forces: bool = True,
    relax_cell: bool = True,
    stress_available: bool = True,
    stress_finite: bool = True,
) -> bool:
    return bool(
        runtime_success
        and optimizer_converged
        and max_force_eV_per_A is not None
        and math.isfinite(max_force_eV_per_A)
        and max_force_eV_per_A <= fmax_eV_per_A
        and natom_preserved
        and composition_preserved
        and species_index_preserved
        and final_structure_valid
        and finite_energy_and_forces
        and (not relax_cell or (stress_available and stress_finite))
    )


def relaxation_failure_state_v2(
    *,
    runtime_success: bool,
    unsupported_element: bool,
    optimizer_converged: bool,
    optimizer_steps: int,
    configured_steps: int,
    max_force_eV_per_A: float | None,
    fmax_eV_per_A: float,
    final_geometry_gate_pass: bool,
    natom_preserved: bool,
    composition_preserved: bool,
    species_index_preserved: bool,
    finite_energy_and_forces: bool,
    relax_cell: bool,
    stress_available: bool,
    stress_finite: bool,
) -> dict[str, Any]:
    """Return the strict V2 success predicate and all failure flags.

    The primary code is only a funnel summary. ``failure_flags`` retains every
    failed predicate so that a max-step termination cannot hide a force excess.
    """

    flags: list[str] = []
    if unsupported_element:
        flags.append("unsupported_element")
    if not runtime_success:
        flags.append("runtime_error")
    if runtime_success and not final_geometry_gate_pass:
        flags.append("invalid_final_structure")
    if runtime_success and not natom_preserved:
        flags.append("natom_changed")
    if runtime_success and not composition_preserved:
        flags.append("composition_changed")
    if runtime_success and not species_index_preserved:
        flags.append("species_index_changed")
    if runtime_success and not finite_energy_and_forces:
        flags.append("nonfinite_energy_force")
    if runtime_success and relax_cell and (not stress_available or not stress_finite):
        flags.append("missing_or_nonfinite_stress")
    if runtime_success and not optimizer_converged and optimizer_steps >= configured_steps:
        flags.append("optimizer_max_steps")
    if runtime_success and not optimizer_converged and optimizer_steps < configured_steps:
        flags.append("optimizer_not_converged")
    if (
        runtime_success
        and max_force_eV_per_A is not None
        and math.isfinite(float(max_force_eV_per_A))
        and float(max_force_eV_per_A) > float(fmax_eV_per_A)
    ):
        flags.append("force_above_fmax")
    if runtime_success and (
        max_force_eV_per_A is None or not math.isfinite(float(max_force_eV_per_A))
    ):
        flags.append("nonfinite_energy_force")
    flags = list(dict.fromkeys(flags))
    priority = (
        "runtime_error",
        "unsupported_element",
        "invalid_final_structure",
        "natom_changed",
        "composition_changed",
        "species_index_changed",
        "nonfinite_energy_force",
        "missing_or_nonfinite_stress",
        "optimizer_max_steps",
        "optimizer_not_converged",
        "force_above_fmax",
    )
    primary = next((name for name in priority if name in flags), None)
    return {
        "strict_relax_success": not flags and optimizer_converged,
        "primary_failure_code": primary,
        "failure_flags": flags,
    }


def calculator_stress_capability(calculator: Any) -> tuple[bool, str]:
    properties = getattr(calculator, "implemented_properties", None)
    if properties is not None:
        return "stress" in set(properties), "calculator.implemented_properties"
    return False, "capability_unknown"


def _validate_weight(weight_path: Path | str) -> dict[str, Any]:
    info = file_fingerprint(weight_path)
    if info["bytes"] != CHGNET_WEIGHT_BYTES or info["sha256"] != CHGNET_WEIGHT_SHA256:
        raise RuntimeError("CHGNet 0.3.0 权重字节数或 SHA-256 与已确认值不一致")
    return info


def normalize_chgnet_device(device: str | None) -> str | None:
    """将单卡 worker 的笼统 cuda 请求固定到进程内逻辑 cuda:0。"""

    return "cuda:0" if device == "cuda" else device


def default_chgnet_weight_path() -> Path:
    """返回当前 CHGNet 安装包自带的 0.3.0 权重路径。"""

    model_module = import_module("chgnet.model.model")
    module_path = Path(model_module.__file__).resolve()
    return (
        module_path.parents[1]
        / "pretrained"
        / "0.3.0"
        / "chgnet_0.3.0_e29f68s314m37.pth.tar"
    )


def load_worker_model(*, weight_path: Path | str | None = None, device: str | None = None) -> tuple[Any, Any, dict[str, Any]]:
    """每个 worker 只调用一次，返回模型、calculator 和权重来源。"""

    from chgnet.model.dynamics import CHGNetCalculator
    from chgnet.model.model import CHGNet

    model = CHGNet.load("0.3.0")
    if weight_path is None:
        weight_path = default_chgnet_weight_path()
    weight_info = _validate_weight(weight_path)
    calculator = CHGNetCalculator(
        model=model,
        use_device=normalize_chgnet_device(device),
        on_isolated_atoms="error",
    )
    return model, calculator, weight_info


def chgnet_max_atomic_number(calculator: Any) -> int | None:
    """从已加载模型读取 composition baseline 支持的最大原子序数。"""

    model = getattr(calculator, "model", None)
    composition_model = getattr(model, "composition_model", None)
    linear = getattr(composition_model, "fc", None)
    in_features = getattr(linear, "in_features", None)
    if in_features is None:
        return None
    value = int(in_features)
    return value if value > 0 else None


def unsupported_elements(structure: Any, *, max_atomic_number: int | None) -> list[dict[str, Any]]:
    """返回超出当前 CHGNet composition feature 范围的元素。"""

    if max_atomic_number is None:
        return []
    unsupported = {
        (str(site.specie), int(site.specie.Z))
        for site in structure
        if int(site.specie.Z) > max_atomic_number
    }
    return [
        {"element": element, "atomic_number": atomic_number}
        for element, atomic_number in sorted(unsupported, key=lambda item: item[1])
    ]


def relax_one(
    record: Mapping[str, Any],
    *,
    calculator: Any,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """弛豫一个候选；即使不收敛也尽可能保存最终结构和诊断。"""

    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE
    from pymatgen.core import Structure
    from pymatgen.io.ase import AseAtomsAdaptor

    cfg = {**DEFAULT_RELAX_CONFIG, **dict(config or {})}
    started = time.time()
    candidate_id = str(record["candidate_id"])
    source = record.get("s1_structure")
    result: dict[str, Any] = {
        "schema_version": SCHEMA_CHGNET_RECORD,
        "candidate_id": candidate_id,
        "experiment": record.get("experiment"),
        "attempt": int(record.get("attempt", 1)),
        "config": cfg,
        "config_sha256": stable_json_sha256(cfg),
        "runtime_success": False,
        "optimizer_converged": False,
        "relax_success": False,
        "strict_relax_success": False,
        "primary_failure_code": None,
        "failure_flags": [],
    }
    try:
        initial = source if isinstance(source, Structure) else Structure.from_dict(source)
        supported_max = chgnet_max_atomic_number(calculator)
        unsupported = unsupported_elements(initial, max_atomic_number=supported_max)
        if unsupported:
            result.update(
                {
                    "failure_code": "chgnet_unsupported_element",
                    "primary_failure_code": "unsupported_element",
                    "failure_flags": ["unsupported_element"],
                    "chgnet_supported_max_atomic_number": supported_max,
                    "unsupported_elements": unsupported,
                    "error_type": "UnsupportedElementError",
                    "error": (
                        "候选结构含有超出当前 CHGNet composition feature 范围的元素："
                        f"{unsupported}；最大支持原子序数为 {supported_max}"
                    ),
                }
            )
            result["elapsed_seconds"] = time.time() - started
            return result
        atoms = AseAtomsAdaptor.get_atoms(initial)
        atoms.calc = calculator
        initial_energy = float(atoms.get_potential_energy())
        filtered = FrechetCellFilter(atoms) if cfg["relax_cell"] else atoms
        optimizer = FIRE(filtered, logfile=None)
        converged = bool(
            optimizer.run(
                fmax=float(cfg["fmax_eV_per_A"]),
                steps=int(cfg["steps"]),
            )
        )
        final_energy = float(atoms.get_potential_energy())
        forces = atoms.get_forces()
        max_force = float((forces**2).sum(axis=1).max() ** 0.5) if len(forces) else 0.0
        stress_capable, stress_capability_source = calculator_stress_capability(calculator)
        stress = atoms.get_stress().tolist() if stress_capable else None
        stress_available = stress is not None
        stress_finite = bool(
            stress_available
            and all(math.isfinite(float(value)) for value in stress)
        )
        final = AseAtomsAdaptor.get_structure(atoms)
        natom_preserved = len(final) == len(initial)
        composition_preserved = final.composition == initial.composition
        species_index_preserved = tuple(str(site.specie) for site in final) == tuple(
            str(site.specie) for site in initial
        )
        finite_energy_and_forces = bool(
            math.isfinite(initial_energy)
            and math.isfinite(final_energy)
            and all(math.isfinite(float(value)) for value in forces.flat)
        )
        final_valid = bool(
            len(final) > 0
            and math.isfinite(final.volume)
            and final.volume > 0
            and all(math.isfinite(float(value)) for row in final.lattice.matrix for value in row)
        )
        optimizer_steps = int(getattr(optimizer, "nsteps", -1))
        failure_state = relaxation_failure_state_v2(
            runtime_success=True,
            unsupported_element=False,
            optimizer_converged=converged,
            optimizer_steps=optimizer_steps,
            configured_steps=int(cfg["steps"]),
            max_force_eV_per_A=max_force,
            fmax_eV_per_A=float(cfg["fmax_eV_per_A"]),
            final_geometry_gate_pass=final_valid,
            natom_preserved=natom_preserved,
            composition_preserved=composition_preserved,
            species_index_preserved=species_index_preserved,
            finite_energy_and_forces=finite_energy_and_forces,
            relax_cell=bool(cfg["relax_cell"]),
            stress_available=stress_available,
            stress_finite=stress_finite,
        )
        success = bool(failure_state["strict_relax_success"])
        result.update(
            {
                "runtime_success": True,
                "optimizer_converged": converged,
                "relax_success": success,
                "strict_relax_success": success,
                "failure_code": failure_state["primary_failure_code"],
                "primary_failure_code": failure_state["primary_failure_code"],
                "failure_flags": failure_state["failure_flags"],
                "initial_energy_total_eV": initial_energy,
                "final_energy_total_eV": final_energy,
                "final_energy_per_atom_eV": final_energy / len(final),
                "max_force_eV_per_A": max_force,
                "final_stress_eV_per_A3": stress,
                "stress_available": stress_available,
                "stress_finite": stress_finite,
                "stress_capability_source": stress_capability_source,
                "optimizer_steps": optimizer_steps,
                "natom_preserved": natom_preserved,
                "composition_preserved": composition_preserved,
                "species_index_preserved": species_index_preserved,
                "finite_energy_and_forces": finite_energy_and_forces,
                "final_structure_valid": final_valid,
                "s2_structure": compact_structure(final),
            }
        )
    except Exception as exc:
        result.update(
            {
                "failure_code": "chgnet_runtime_error",
                "primary_failure_code": "runtime_error",
                "failure_flags": ["runtime_error"],
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        )
    result["elapsed_seconds"] = time.time() - started
    return result


def run_relaxation(
    records: Iterable[Mapping[str, Any]],
    *,
    output_dir: Path | str,
    weight_path: Path | str | None = None,
    device: str | None = None,
    config: Mapping[str, Any] | None = None,
    resume: bool = False,
    retry_failed: bool = False,
    num_shards: int = 1,
    shard_index: int = 0,
    summarize: bool = True,
) -> dict[str, Any]:
    """单 worker 顺序弛豫候选，并由原子 work record 重建汇总。"""

    output = Path(output_dir)
    work = output / "work"
    work.mkdir(parents=True, exist_ok=True)
    if num_shards < 1 or shard_index < 0 or shard_index >= num_shards:
        raise ValueError("CHGNet shard 参数必须满足 0 <= shard_index < num_shards")
    cfg = {**DEFAULT_RELAX_CONFIG, **dict(config or {})}
    cfg_hash = stable_json_sha256(cfg)
    all_source = sorted(records, key=lambda row: str(row["candidate_id"]))
    expected_ids = [str(row["candidate_id"]) for row in all_source]
    shard_source = [
        row
        for row in all_source
        if int(stable_json_sha256(str(row["candidate_id"]))[:16], 16) % num_shards == shard_index
    ]
    _, calculator, weight_info = load_worker_model(weight_path=weight_path, device=device)
    shard_results = []
    for source in shard_source:
        candidate_id = str(source["candidate_id"])
        input_hash = stable_json_sha256(source["s1_structure"])
        work_path = work / f"{stable_json_sha256(candidate_id)[:32]}.json"
        if work_path.exists():
            from shared.runtime_support.dpo_candidate_io import read_json
            old = read_json(work_path)
            matches = resume_record_matches(old, input_sha256=input_hash, config_sha256=cfg_hash)
            if not resume:
                raise RuntimeError(f"正式 work record 已存在，需显式 --resume：{candidate_id}")
            if not matches:
                raise RuntimeError(f"恢复记录的输入或配置哈希不一致：{candidate_id}")
            if old.get("relax_success") or not retry_failed:
                shard_results.append(old)
                continue
        enriched = dict(source)
        enriched["input_sha256"] = input_hash
        result = relax_one(enriched, calculator=calculator, config=cfg)
        result["input_sha256"] = input_hash
        result["config_sha256"] = cfg_hash
        result["chgnet_weight"] = weight_info
        write_json_atomic(work_path, result)
        shard_results.append(result)
    if not summarize:
        return {
            "num_expected_total": len(expected_ids),
            "num_shards": num_shards,
            "shard_index": shard_index,
            "num_shard_records": len(shard_results),
            "num_shard_success": sum(bool(row.get("relax_success")) for row in shard_results),
        }
    return summarize_relaxation(output, expected_candidate_ids=expected_ids, config=cfg, weight_info=weight_info)


def audit_relaxation_resume_state(
    records: Iterable[Mapping[str, Any]],
    *,
    output_dir: Path | str,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Check whether existing work records belong to the current S1/config lineage.

    Missing records are a normal partial run and remain resumable.  Existing
    records are reusable only when their candidate ID is expected and both
    hashes match the exact values used by :func:`run_relaxation`.
    """

    cfg = {**DEFAULT_RELAX_CONFIG, **dict(config or {})}
    config_sha256 = stable_json_sha256(cfg)
    expected_inputs: dict[str, str] = {}
    duplicate_expected: set[str] = set()
    for source in records:
        candidate_id = str(source["candidate_id"])
        if candidate_id in expected_inputs:
            duplicate_expected.add(candidate_id)
        expected_inputs[candidate_id] = stable_json_sha256(source["s1_structure"])

    work_paths = sorted((Path(output_dir) / "work").glob("*.json"))
    work_by_id: dict[str, list[Mapping[str, Any]]] = {}
    corrupt: list[dict[str, str]] = []
    for path in work_paths:
        try:
            row = read_json(path)
            candidate_id = str(row["candidate_id"])
        except Exception as exc:
            corrupt.append(
                {
                    "file": path.name,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
            continue
        work_by_id.setdefault(candidate_id, []).append(row)

    expected_ids = set(expected_inputs)
    actual_ids = set(work_by_id)
    duplicate_work = sorted(candidate_id for candidate_id, rows in work_by_id.items() if len(rows) > 1)
    extra = sorted(actual_ids - expected_ids)
    missing = sorted(expected_ids - actual_ids)
    input_mismatch: list[str] = []
    config_mismatch: list[str] = []
    matched = 0
    for candidate_id in sorted(expected_ids & actual_ids):
        rows = work_by_id[candidate_id]
        row = rows[0]
        input_matches = row.get("input_sha256") == expected_inputs[candidate_id]
        config_matches = row.get("config_sha256") == config_sha256
        if not input_matches:
            input_mismatch.append(candidate_id)
        if not config_matches:
            config_mismatch.append(candidate_id)
        if len(rows) == 1 and input_matches and config_matches:
            matched += 1

    incompatible = bool(
        duplicate_expected
        or duplicate_work
        or corrupt
        or extra
        or input_mismatch
        or config_mismatch
    )
    return {
        "schema": "scafvpa_chgnet_resume_audit_v2",
        "compatible": not incompatible,
        "config_sha256": config_sha256,
        "expected_count": len(expected_inputs),
        "work_record_count": len(work_paths),
        "matched_count": matched,
        "missing_candidate_ids": missing,
        "extra_candidate_ids": extra,
        "input_hash_mismatch_candidate_ids": input_mismatch,
        "config_hash_mismatch_candidate_ids": config_mismatch,
        "duplicate_candidate_ids": duplicate_work,
        "duplicate_expected_candidate_ids": sorted(duplicate_expected),
        "corrupt_work_records": corrupt,
    }


def summarize_relaxation(
    output_dir: Path | str,
    *,
    expected_candidate_ids: Iterable[str],
    config: Mapping[str, Any] | None = None,
    weight_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """所有 GPU shard 完成后，按预期 candidate ID 重建唯一正式汇总。"""

    output = Path(output_dir)
    cfg = {**DEFAULT_RELAX_CONFIG, **dict(config or {})}
    cfg_hash = stable_json_sha256(cfg)
    expected = sorted(map(str, expected_candidate_ids))
    all_results = [read_json(path) for path in sorted((output / "work").glob("*.json"))]
    all_results.sort(key=lambda row: str(row["candidate_id"]))
    actual = [str(row["candidate_id"]) for row in all_results]
    if len(actual) != len(set(actual)):
        raise RuntimeError("CHGNet work records 中 candidate_id 重复")
    if actual != expected:
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        raise RuntimeError(f"CHGNet shard work records 不完整：missing={missing[:20]} extra={extra[:20]}")
    bad_config = [row["candidate_id"] for row in all_results if row.get("config_sha256") != cfg_hash]
    if bad_config:
        raise RuntimeError(f"CHGNet shard config hash 不一致：{bad_config[:20]}")
    if weight_info is None:
        weights = {stable_json_sha256(row.get("chgnet_weight")): row.get("chgnet_weight") for row in all_results}
        if len(weights) != 1:
            raise RuntimeError("不同 CHGNet shard 使用了不一致的权重来源")
        weight_info = next(iter(weights.values()))
    success = [row for row in all_results if row.get("relax_success")]
    failures = [row for row in all_results if not row.get("relax_success")]
    write_jsonl_atomic(output / "chgnet_relax_records_all.jsonl", all_results)
    write_jsonl_atomic(
        output / "candidate_manifest_all.jsonl",
        [
            {
                "candidate_id": row["candidate_id"],
                "experiment": row.get("experiment"),
                "input_sha256": row.get("input_sha256"),
                "relax_success": row.get("relax_success"),
                "failure_code": row.get("failure_code"),
            }
            for row in all_results
        ],
    )
    write_jsonl_atomic(
        output / "chgnet_relaxed_structures_all.jsonl",
        [{"candidate_id": row["candidate_id"], "relax_success": row["relax_success"], "s2_structure": row.get("s2_structure")} for row in all_results],
    )
    write_jsonl_atomic(
        output / "chgnet_relaxed_structures_success.jsonl",
        [{"candidate_id": row["candidate_id"], "s2_structure": row["s2_structure"]} for row in success],
    )
    write_jsonl_atomic(output / "chgnet_failures.jsonl", failures)
    write_jsonl_atomic(
        output / "chgnet_trajectory_summary.jsonl",
        [
            {
                "candidate_id": row["candidate_id"],
                "optimizer_steps": row.get("optimizer_steps"),
                "optimizer_converged": row.get("optimizer_converged"),
                "initial_energy_total_eV": row.get("initial_energy_total_eV"),
                "final_energy_total_eV": row.get("final_energy_total_eV"),
                "max_force_eV_per_A": row.get("max_force_eV_per_A"),
                "elapsed_seconds": row.get("elapsed_seconds"),
            }
            for row in all_results
        ],
    )
    columns = ["candidate_id", "experiment", "runtime_success", "optimizer_converged", "relax_success", "failure_code", "optimizer_steps", "max_force_eV_per_A", "final_energy_total_eV", "final_energy_per_atom_eV", "elapsed_seconds"]
    write_csv_atomic(output / "chgnet_relax_status.csv", all_results, columns)
    summary = {"num_records": len(all_results), "num_relax_success": len(success), "num_failed": len(failures), "config": cfg, "weight": dict(weight_info)}
    write_json_atomic(output / "chgnet_summary.json", summary)
    write_json_atomic(output / "config.resolved.json", cfg)
    write_json_atomic(
        output / "provenance.json",
        {
            "schema_version": "scafvpa_dpo_chgnet_provenance_v1",
            "config_sha256": cfg_hash,
            "chgnet_weight": weight_info,
            "candidate_input_sha256": stable_json_sha256(
                [{"candidate_id": row["candidate_id"], "input_sha256": row.get("input_sha256")} for row in all_results]
            ),
        },
    )
    write_json_atomic(
        output / "_SUCCESS.json",
        {"status": "success", "num_records": len(all_results), "num_relax_success": len(success), "config_sha256": cfg_hash},
    )
    return summary
