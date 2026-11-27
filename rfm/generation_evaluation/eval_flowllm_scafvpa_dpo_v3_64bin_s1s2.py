from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import torch

ROOT = Path("/yourpath")
DATA = ROOT
S1_PT = DATA / 'flowllm_refined_10000.pt'

SCAF_CODE = Path(os.environ.get('FLOWLLM_SCAF_METRIC_CODE','/yourpath'))
SCAF_RUN = Path("/yourpath")
SCALER = SCAF_RUN / 'group_scaler_contract_64bin_origin_v3.json'
PREFERENCE = SCAF_RUN / 'group_preference_contract_64bin_origin_v3.json'
BASE = Path("/yourpath")

OUT_ROOT = DATA / 'flowllm_scafvpa_dpo_v3_64bin_s1s2'
CHGNET_DIR = OUT_ROOT / 'chgnet_exact_scafvpa_contract'
MANIFEST = OUT_ROOT / 'flowllm_s1_manifest.jsonl'
PER_SAMPLE = OUT_ROOT / 'flowllm_scafvpa_s1s2_metrics.csv'
SUMMARY = OUT_ROOT / 'flowllm_scafvpa_s1s2_summary.json'
PREFLIGHT_JSON = OUT_ROOT / 'preflight.json'

EXPECTED_N = 10000

sys.path.insert(0, str(SCAF_CODE))

from shared.runtime_support.dpo_candidate_io import read_json, read_jsonl, stable_json_sha256  # noqa: E402
from shared.physical_relaxation.dpo_chgnet_relax import CHGNET_WEIGHT_SHA256, DEFAULT_RELAX_CONFIG, audit_relaxation_resume_state, load_worker_model, relax_one, relaxation_failure_state_v2, run_relaxation
from shared.repair_metrics.dpo_v2_metrics import combined_c_metric_v2, geometry_gate_v2, metric_contract_v2, raw_structure_difference_v2
from shared.generation_evaluation.dpo_v3_analysis import summarize_rollout_v3  # noqa: E402
if os.environ.get('FLOWLLM_SCAF_METRIC_VARIANT','64bin') == '64bin':
    from diffusion.preference_mining.dpo_v3_64bin_origin import _verify_implementation_manifest  # noqa: E402
    from shared.runtime_support.scafvpa_64bin_contract import validate_64bin_sft_assets  # noqa: E402
else:
    _verify_implementation_manifest = None
    validate_64bin_sft_assets = None

EXPERIMENT_LABEL='flowllm_baseline_scafvpa_dpo_v3_64bin'
RESULT_SCHEMA='flowllm_scafvpa_dpo_v3_64bin_s1s2_baseline_v1'
COMPARISON_TARGET='ScafVPA completed DPO_V3 Origin-only, coord_bins=64'
PASS_MARKER='FLOWLLM_SCAFVPA_DPO_V3_64BIN_S1S2=PASS'


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(text)
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True, allow_nan=False))


def torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:
        return torch.load(path, map_location='cpu')


def compact_s1_from_pt(row: Mapping[str, Any]) -> dict[str, Any]:
    from pymatgen.core import Element, Lattice, Structure

    atomic_numbers = np.asarray(row['atomic_numbers'], dtype=np.int64)
    frac = np.asarray(row['frac_coords'], dtype=np.float64)
    lattice = np.asarray(row['lattice'], dtype=np.float64)

    if atomic_numbers.ndim != 1 or len(atomic_numbers) == 0:
        raise ValueError('invalid atomic_numbers')
    if frac.shape != (len(atomic_numbers), 3):
        raise ValueError(f'invalid frac_coords shape {frac.shape}')
    if lattice.shape != (3, 3):
        raise ValueError(f'invalid lattice shape {lattice.shape}')
    if not (np.isfinite(frac).all() and np.isfinite(lattice).all()):
        raise ValueError('non-finite S1 arrays')

    species = [Element.from_Z(int(z)).symbol for z in atomic_numbers]
    structure = Structure(
        Lattice(lattice),
        species,
        frac,
        coords_are_cartesian=False,
        to_unit_cell=True,
    )
    return structure.as_dict()


def load_contracts() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    for path in (SCAF_CODE, SCAF_RUN, SCALER, PREFERENCE, BASE, S1_PT):
        if not path.exists():
            raise FileNotFoundError(path)

    bins = validate_64bin_sft_assets()['bin_counts']
    expected_bins = {'coord_bins': 64, 'ratio_bins': 16, 'volume_bins': 32}
    if bins != expected_bins:
        raise RuntimeError(f'64-bin contract mismatch: {bins} != {expected_bins}')

    implementation = _verify_implementation_manifest()
    scaler = read_json(SCALER)
    preference = read_json(PREFERENCE)
    base = read_json(BASE)

    if scaler.get('schema') != 'scafvpa_group_scaler_contract_v3':
        raise RuntimeError('unexpected scaler schema')
    if scaler.get('experiment') != 'origin_D7' or scaler.get('fit_split') != 'train':
        raise RuntimeError('unexpected scaler experiment/fit split')
    if scaler.get('weights') != {'dX': 0.5, 'dG': 0.5}:
        raise RuntimeError('unexpected C weights')
    if float(scaler.get('normalization_clip', -1)) != 2.0:
        raise RuntimeError('unexpected normalization clip')

    components = scaler.get('components', {})
    for key, unit in (('dX12', 'angstrom'), ('dG12', 'dimensionless')):
        record = components.get(key)
        if not isinstance(record, Mapping):
            raise RuntimeError(f'missing frozen scaler component: {key}')
        if record.get('unit') != unit:
            raise RuntimeError(f'{key} unit mismatch: {record.get("unit")} != {unit}')
        if float(record.get('percentile', -1)) != 95.0 or record.get('method') != 'linear':
            raise RuntimeError(f'{key} must be P95 linear')
        if not math.isfinite(float(record.get('scale', float('nan')))) or float(record['scale']) <= 0:
            raise RuntimeError(f'invalid {key} scale')

    scaler_payload = {k: v for k, v in scaler.items() if k != 'group_scaler_contract_sha256'}
    if stable_json_sha256(scaler_payload) != scaler.get('group_scaler_contract_sha256'):
        raise RuntimeError('frozen scaler SHA256 mismatch')

    if stable_json_sha256(base.get('metric_contract')) != stable_json_sha256(metric_contract_v2()):
        raise RuntimeError('live ScafVPA metric kernel differs from frozen base contract')

    if preference.get('schema') != 'scafvpa_group_preference_contract_v3':
        raise RuntimeError('unexpected preference contract schema')
    q25 = preference.get('repair_tiers', {}).get('q25')
    if not isinstance(q25, (int, float)) or not math.isfinite(float(q25)):
        raise RuntimeError('invalid frozen preference q25')

    cfg = dict(DEFAULT_RELAX_CONFIG)
    exact_cfg = {
        'model_version': '0.3.0',
        'optimizer': 'FIRE',
        'cell_filter': 'FrechetCellFilter',
        'relax_cell': True,
        'fmax_eV_per_A': 0.1,
        'steps': 500,
        'on_isolated_atoms': 'error',
    }
    if cfg != exact_cfg:
        raise RuntimeError(f'ScafVPA CHGNet contract drift: {cfg}')

    print(
        'SCAFVPA_DPO_V3_64BIN_CONTRACT=PASS '
        f'sX12_A={components["dX12"]["scale"]} '
        f'sG12={components["dG12"]["scale"]} '
        f'scaler_sha={scaler["group_scaler_contract_sha256"]}',
        flush=True,
    )
    print(f'CHGNET_CONTRACT=PASS {cfg}', flush=True)
    print(f'CHGNET_WEIGHT_SHA256_EXPECTED={CHGNET_WEIGHT_SHA256}', flush=True)
    return scaler, preference, base, implementation


def load_s1_and_build_records(base: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    source = torch_load(S1_PT)
    if not isinstance(source, list) or len(source) != EXPECTED_N:
        raise RuntimeError(f'S1 PT must contain exactly {EXPECTED_N} rows')

    by_id = {int(row['sample_id']): row for row in source}
    if set(by_id) != set(range(EXPECTED_N)):
        raise RuntimeError('S1 sample_id universe must be exactly 0..9999')

    parser_contract = base['parser_geometry_contract']
    vpa_record = base['mp20_volume_per_atom_domain_support_A3']
    vpa_range = (float(vpa_record['min']), float(vpa_record['max']))

    all_rows: list[dict[str, Any]] = []
    relax_records: list[dict[str, Any]] = []
    for sid in range(EXPECTED_N):
        pt_row = by_id[sid]
        structure = compact_s1_from_pt(pt_row)
        try:
            gate = geometry_gate_v2(
                structure,
                parser_contract=parser_contract,
                mp20_vpa_range=vpa_range,
            )
        except Exception as exc:
            gate = {
                'physical_geometry_gate_pass': False,
                'failure_code': 's1_geometry_exception',
                'error': f'{type(exc).__name__}: {exc}',
            }
        passed = bool(gate.get('physical_geometry_gate_pass'))
        cid = f'flowllm-s1s2-{sid:05d}'
        row = {
            'sample_id': sid,
            'candidate_id': cid,
            's1_structure': structure,
            's1_geometry': gate,
            's1_geometry_gate_pass': passed,
        }
        all_rows.append(row)
        if passed:
            relax_records.append({
                'candidate_id': cid,
                'experiment': EXPERIMENT_LABEL,
                'attempt': 1,
                's1_structure': structure,
            })

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(MANIFEST) + '.tmp')
    with open(tmp, 'w') as f:
        for row in all_rows:
            f.write(json.dumps(row, allow_nan=False) + '\n')
    os.replace(tmp, MANIFEST)

    print(
        f'S1_MANIFEST=PASS total={len(all_rows)} '
        f'geometry_gate_pass={len(relax_records)}',
        flush=True,
    )
    return all_rows, relax_records


def release_only_known_holder() -> None:
    pidfile = ROOT / 'hold_gpu0.pid'
    if not pidfile.exists():
        print('GPU_HOLDER=NOT_PRESENT', flush=True)
        return
    try:
        pid = int(pidfile.read_text().strip())
    except Exception:
        pidfile.unlink(missing_ok=True)
        print('GPU_HOLDER=STALE_PIDFILE_REMOVED', flush=True)
        return

    cmdpath = Path(f'/proc/{pid}/cmdline')
    if not cmdpath.exists():
        pidfile.unlink(missing_ok=True)
        print('GPU_HOLDER=STALE_PIDFILE_REMOVED', flush=True)
        return

    cmd = cmdpath.read_bytes().replace(b'\x00', b' ').decode(errors='replace')
    if str(Path('/yourpath') / 'hold_gpu0.py') not in cmd:
        raise RuntimeError(f'hold_gpu0.pid points to unrelated live process PID={pid}; refusing to kill it')

    os.kill(pid, signal.SIGTERM)
    for _ in range(40):
        if not Path(f'/proc/{pid}').exists():
            break
        time.sleep(0.25)
    if Path(f'/proc/{pid}').exists():
        os.kill(pid, signal.SIGKILL)
    pidfile.unlink(missing_ok=True)
    print(f'GPU_HOLDER_RELEASE=PASS pid={pid}', flush=True)


def gpu_preflight(relax_records: list[dict[str, Any]]) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable in ScafVPA environment')
    torch.cuda.set_device(0)
    free, total = torch.cuda.mem_get_info(0)
    print(
        f'GPU0={torch.cuda.get_device_name(0)} '
        f'free_GiB={free/1024**3:.2f} total_GiB={total/1024**3:.2f}',
        flush=True,
    )
    if free < 8 * 1024**3:
        raise RuntimeError('GPU0 has <8 GiB free; refusing to start formal CHGNet relaxation')
    if not relax_records:
        raise RuntimeError('zero S1 geometry-pass records')

    # Use a small real S1 to exercise the exact ScafVPA model/calculator/ASE path.
    from pymatgen.core import Structure
    probe = min(relax_records, key=lambda row: len(Structure.from_dict(row['s1_structure'])))
    _, calculator, weight_info = load_worker_model(device='cuda')
    if weight_info.get('sha256') != CHGNET_WEIGHT_SHA256:
        raise RuntimeError('CHGNet weight SHA mismatch during preflight')

    # Use the exact 500-step contract. We require a complete runtime result, not necessarily strict success,
    # because a scientifically valid candidate may legitimately hit the 500-step ceiling.
    result = relax_one(probe, calculator=calculator, config=DEFAULT_RELAX_CONFIG)
    if not result.get('runtime_success'):
        raise RuntimeError(f'CHGNet real-sample preflight failed: {result.get("error") or result.get("failure_code")}')
    if not result.get('s2_structure'):
        raise RuntimeError('CHGNet preflight produced no S2 structure')
    for field in ('initial_energy_total_eV', 'final_energy_total_eV'):
        value = result.get(field)
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise RuntimeError(f'non-finite {field} in CHGNet preflight')

    payload = {
        'candidate_id': probe['candidate_id'],
        'config': result['config'],
        'config_sha256': result['config_sha256'],
        'chgnet_weight': weight_info,
        'runtime_success': result['runtime_success'],
        'strict_relax_success_before_scafvpa_s2_gate': result['strict_relax_success'],
        'optimizer_steps': result.get('optimizer_steps'),
        'max_force_eV_per_A': result.get('max_force_eV_per_A'),
        'initial_energy_total_eV': result.get('initial_energy_total_eV'),
        'final_energy_total_eV': result.get('final_energy_total_eV'),
    }
    atomic_write_json(PREFLIGHT_JSON, payload)
    print(
        'REAL_CHGNET_500STEP_PREFLIGHT=PASS '
        f'candidate={probe["candidate_id"]} steps={result.get("optimizer_steps")} '
        f'strict_before_s2_gate={result.get("strict_relax_success")}',
        flush=True,
    )
    return payload


def assert_no_duplicate_formal_job() -> None:
    marker = 'rfm/generation_evaluation/eval_flowllm_scafvpa_dpo_v3_64bin_s1s2.py'
    duplicates = []
    proc = Path('/proc')
    for child in proc.iterdir():
        if not child.name.isdigit():
            continue
        pid = int(child.name)
        if pid == os.getpid():
            continue
        cmdline = child / 'cmdline'
        try:
            command = cmdline.read_bytes().replace(b'\x00', b' ').decode(errors='replace')
        except Exception:
            continue
        if marker in command and '--run' in command:
            duplicates.append((pid, command))
    if duplicates:
        raise RuntimeError(f'formal S1->S2 job already running: {duplicates}')
    print('NO_DUPLICATE_FORMAL_JOB=PASS', flush=True)


def preflight() -> None:
    assert_no_duplicate_formal_job()
    scaler, preference, base, implementation = load_contracts()
    all_rows, relax_records = load_s1_and_build_records(base)
    release_only_known_holder()
    probe = gpu_preflight(relax_records)

    audit = audit_relaxation_resume_state(
        relax_records,
        output_dir=CHGNET_DIR,
        config=DEFAULT_RELAX_CONFIG,
    )
    if not audit['compatible']:
        raise RuntimeError(f'incompatible existing CHGNet work state: {audit}')

    print(
        'RESUME_AUDIT=PASS '
        f'expected={audit["expected_count"]} '
        f'matched={audit["matched_count"]} '
        f'missing={len(audit["missing_candidate_ids"])}',
        flush=True,
    )
    print('ALL_PREFLIGHTS=PASS', flush=True)


def finite_number(value: Any) -> float | None:
    if isinstance(value, (int, float, np.integer, np.floating)):
        out = float(value)
        if math.isfinite(out):
            return out
    return None


def distribution(values: list[float], *, total_n: int = EXPECTED_N) -> dict[str, Any]:
    if not values:
        return {
            'count': 0,
            'valid_yield': 0.0,
            'mean': None,
            'median': None,
            'q75': None,
            'q90': None,
            'q95': None,
            'min': None,
            'max': None,
        }
    array = np.asarray(values, dtype=np.float64)
    return {
        'count': int(array.size),
        'valid_yield': float(array.size / total_n),
        'mean': float(np.mean(array)),
        'median': float(np.median(array)),
        'q75': float(np.percentile(array, 75, method='linear')),
        'q90': float(np.percentile(array, 90, method='linear')),
        'q95': float(np.percentile(array, 95, method='linear')),
        'min': float(np.min(array)),
        'max': float(np.max(array)),
    }


def formal_run() -> None:
    scaler, preference, base, implementation = load_contracts()
    all_rows, relax_records = load_s1_and_build_records(base)

    audit = audit_relaxation_resume_state(
        relax_records,
        output_dir=CHGNET_DIR,
        config=DEFAULT_RELAX_CONFIG,
    )
    if not audit['compatible']:
        raise RuntimeError(f'incompatible existing CHGNet work state: {audit}')

    print(
        'FORMAL_CHGNET_START '
        f'submitted={len(relax_records)} resume_matched={audit["matched_count"]}',
        flush=True,
    )

    chg_summary = run_relaxation(
        relax_records,
        output_dir=CHGNET_DIR,
        device='cuda',
        config=DEFAULT_RELAX_CONFIG,
        resume=True,
        retry_failed=False,
        summarize=True,
    )
    print(f'FORMAL_CHGNET_COMPLETE {chg_summary}', flush=True)

    result_path = CHGNET_DIR / 'chgnet_relax_records_all.jsonl'
    if not result_path.is_file():
        raise FileNotFoundError(result_path)
    result_by_id = {str(row['candidate_id']): row for row in read_jsonl(result_path)}
    if set(result_by_id) != {str(row['candidate_id']) for row in relax_records}:
        raise RuntimeError('CHGNet result candidate universe mismatch')

    parser_contract = base['parser_geometry_contract']
    vpa_record = base['mp20_volume_per_atom_domain_support_A3']
    vpa_range = (float(vpa_record['min']), float(vpa_record['max']))
    components = scaler['components']

    output_rows: list[dict[str, Any]] = []
    analysis_rows: list[dict[str, Any]] = []
    energy_drop_per_atom: list[float] = []
    optimizer_steps_values: list[float] = []
    failure_codes = Counter()

    for source in all_rows:
        sid = int(source['sample_id'])
        cid = str(source['candidate_id'])
        row: dict[str, Any] = {
            'sample_id': sid,
            'candidate_id': cid,
            's1_geometry_gate_pass': bool(source['s1_geometry_gate_pass']),
            'chgnet_submitted': bool(source['s1_geometry_gate_pass']),
            'runtime_success': False,
            'strict_relax_success': False,
            's2_geometry_gate_pass': False,
            'c12_raw_computable': False,
            'c12_scaler_eligible': False,
            'c12_normalized_valid': False,
            'dX12_A': None,
            'dG12': None,
            'c12': None,
            'deltaE_eV_per_atom': None,
            'optimizer_steps': None,
            'failure_code': None,
            'failure_flags': '',
            'c12_error': None,
        }

        result = result_by_id.get(cid)
        if result is not None:
            compact = result.get('s2_structure') or {}
            s2_payload = compact.get('pymatgen_structure') or compact
            row['runtime_success'] = bool(result.get('runtime_success'))
            row['optimizer_steps'] = result.get('optimizer_steps')

            if isinstance(result.get('optimizer_steps'), int) and int(result['optimizer_steps']) >= 0:
                optimizer_steps_values.append(float(result['optimizer_steps']))

            initial_e = finite_number(result.get('initial_energy_total_eV'))
            final_e = finite_number(result.get('final_energy_total_eV'))
            natom = int((compact or {}).get('natom') or 0)
            if initial_e is not None and final_e is not None and natom > 0:
                drop_per_atom = (initial_e - final_e) / natom
                row['deltaE_eV_per_atom'] = float(drop_per_atom)
                energy_drop_per_atom.append(float(drop_per_atom))

            if s2_payload:
                try:
                    s2_gate = geometry_gate_v2(
                        s2_payload,
                        parser_contract=parser_contract,
                        mp20_vpa_range=vpa_range,
                    )
                except Exception as exc:
                    s2_gate = {
                        'physical_geometry_gate_pass': False,
                        'failure_code': 's2_geometry_exception',
                        'error': f'{type(exc).__name__}: {exc}',
                    }
                row['s2_geometry_gate_pass'] = bool(s2_gate.get('physical_geometry_gate_pass'))
            else:
                s2_gate = {'physical_geometry_gate_pass': False}

            failure = relaxation_failure_state_v2(
                runtime_success=bool(result.get('runtime_success')),
                unsupported_element='unsupported_element' in result.get('failure_flags', []),
                optimizer_converged=bool(result.get('optimizer_converged')),
                optimizer_steps=int(result.get('optimizer_steps', -1)),
                configured_steps=int(result.get('config', {}).get('steps', 500)),
                max_force_eV_per_A=result.get('max_force_eV_per_A'),
                fmax_eV_per_A=float(result.get('config', {}).get('fmax_eV_per_A', 0.1)),
                final_geometry_gate_pass=bool(row['s2_geometry_gate_pass']),
                natom_preserved=bool(result.get('natom_preserved')),
                composition_preserved=bool(result.get('composition_preserved')),
                species_index_preserved=bool(result.get('species_index_preserved')),
                finite_energy_and_forces=bool(result.get('finite_energy_and_forces')),
                relax_cell=bool(result.get('config', {}).get('relax_cell', True)),
                stress_available=bool(result.get('stress_available')),
                stress_finite=bool(result.get('stress_finite')),
            )
            row['strict_relax_success'] = bool(failure['strict_relax_success'])
            row['failure_code'] = failure.get('primary_failure_code')
            row['failure_flags'] = ';'.join(failure.get('failure_flags', []))
            failure_codes[str(row['failure_code'] or 'success')] += 1

            if row['s1_geometry_gate_pass'] and row['s2_geometry_gate_pass'] and s2_payload:
                try:
                    raw = raw_structure_difference_v2(
                        source['s1_structure'],
                        s2_payload,
                        candidate_id=cid,
                        source_stage='S1',
                        basis_contract={
                            'status': 'preserved',
                            'source': 'ASE/CHGNet in-place optimization preserves atoms ordering and row-vector cell basis',
                            'basis_contract_sha256': stable_json_sha256(result.get('config', {})),
                        },
                        hungarian_audit=True,
                    )
                    row['c12_raw_computable'] = True
                    row['c12_scaler_eligible'] = bool(row['strict_relax_success'])
                    row['dX12_A'] = float(raw['dX'])
                    row['dG12'] = float(raw['dG'])
                    if row['strict_relax_success']:
                        c12 = combined_c_metric_v2(
                            {'dX': row['dX12_A'], 'dG': row['dG12']},
                            displacement_scale=components['dX12'],
                            gram_scale=components['dG12'],
                        )
                        if not math.isfinite(float(c12)):
                            raise RuntimeError('non-finite C12')
                        row['c12'] = float(c12)
                        row['c12_normalized_valid'] = True
                except Exception as exc:
                    row['c12_error'] = f'{type(exc).__name__}: {exc}'

        output_rows.append(row)
        analysis_rows.append({
            'parser_success': True,
            's1_available': True,
            's1_geometry_gate_pass': bool(row['s1_geometry_gate_pass']),
            'c01_normalized_valid': False,
            'c12_normalized_valid': bool(row['c12_normalized_valid']),
            'strict_relax_success': bool(row['strict_relax_success']),
            'c12': row['c12'],
            'dX12_A': row['dX12_A'],
            'dG12': row['dG12'],
        })

    unexpected_c12_errors = [row for row in output_rows if row['c12_error']]
    if unexpected_c12_errors:
        raise RuntimeError(
            f'{len(unexpected_c12_errors)} C12 kernel errors; first={unexpected_c12_errors[:3]}'
        )

    v3_summary = summarize_rollout_v3(
        analysis_rows,
        round0_q25=float(preference['repair_tiers']['q25']),
    )
    conditional = v3_summary['conditional_repair_distributions']
    headline = {name: conditional[name] for name in ('dX12_A', 'dG12', 'c12')}

    valid_c12 = [row for row in output_rows if row['c12_normalized_valid']]
    strict_count = sum(bool(row['strict_relax_success']) for row in output_rows)
    runtime_count = sum(bool(row['runtime_success']) for row in output_rows)
    s1_gate_count = sum(bool(row['s1_geometry_gate_pass']) for row in output_rows)
    s2_gate_count = sum(bool(row['s2_geometry_gate_pass']) for row in output_rows)

    summary = {
        'schema': RESULT_SCHEMA,
        'comparison_target': COMPARISON_TARGET,
        'n_generated': EXPECTED_N,
        's1_geometry_gate_pass_count': s1_gate_count,
        's1_geometry_gate_pass_yield': s1_gate_count / EXPECTED_N,
        'chgnet_submitted_count': len(relax_records),
        'chgnet_runtime_success_count': runtime_count,
        'chgnet_runtime_success_yield': runtime_count / EXPECTED_N,
        'chgnet_strict_success_count': strict_count,
        'chgnet_strict_success_yield': strict_count / EXPECTED_N,
        's2_geometry_gate_pass_count': s2_gate_count,
        's2_geometry_gate_pass_yield': s2_gate_count / EXPECTED_N,
        'headline_scafvpa_v3': headline,
        'c12_valid_count': len(valid_c12),
        'c12_valid_yield': len(valid_c12) / EXPECTED_N,
        'secondary_means_not_headline': {
            key: (float(np.mean([row[key] for row in valid_c12])) if valid_c12 else None)
            for key in ('dX12_A', 'dG12', 'c12')
        },
        'deltaE_eV_per_atom': distribution(energy_drop_per_atom),
        'optimizer_steps': distribution(optimizer_steps_values),
        'failure_code_counts': dict(sorted(failure_codes.items())),
        'units': {
            'dX12_A': 'angstrom',
            'dG12': 'dimensionless',
            'c12': 'dimensionless',
            'deltaE_eV_per_atom': 'eV/atom',
            'optimizer_steps': 'steps',
        },
        'definitions': {
            'deltaE_eV_per_atom': '(initial_energy_total_eV - final_energy_total_eV) / natom, matching ScafVPA DPO/analyze_prepare_outputs.py',
            'optimizer_steps': 'ASE FIRE optimizer.nsteps, matching ScafVPA dpo_chgnet_relax.py',
            'continuous_metrics_conditioning': 'C12/dX12/dG12 only when C12 normalized valid AND ScafVPA strict_relax_success',
            'failure_imputation': 'forbidden',
        },
        'frozen_C12_scaler': {
            'path': str(SCALER),
            'sha256': scaler['group_scaler_contract_sha256'],
            'dX12': components['dX12'],
            'dG12': components['dG12'],
            'FlowLLM_refit_forbidden': True,
        },
        'chgnet_contract': dict(DEFAULT_RELAX_CONFIG),
        'chgnet_weight_sha256_expected': CHGNET_WEIGHT_SHA256,
        'implementation_sha256': implementation['implementation_sha256'],
        'formal_match_rate_rmsd_status': (
            'NOT_INCLUDED_IN_SCAFVPA_ALIGNED_PRIMARY_OUTPUT: uploaded ScafVPA DPO_V3 code does not define a dedicated S1->S2 Match Rate/RMSD benchmark; do not invent a ScafVPA unit/aggregation.'
        ),
        'prior_flowllm_1500step_proxy_sun_reused': False,
        'prior_1500step_reason_not_reused': 'ScafVPA DPO_V3 freezes FIRE + FrechetCellFilter + relax_cell=True + fmax=0.1 eV/A + steps=500; prior FlowLLM proxy-SUN used max_relax_steps=1500.',
    }

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    tmp_csv = Path(str(PER_SAMPLE) + '.tmp')
    pd.DataFrame(output_rows).sort_values('sample_id').to_csv(tmp_csv, index=False)
    os.replace(tmp_csv, PER_SAMPLE)
    atomic_write_json(SUMMARY, summary)

    verify = pd.read_csv(PER_SAMPLE)
    if len(verify) != EXPECTED_N or verify['sample_id'].nunique() != EXPECTED_N:
        raise RuntimeError('final per-sample CSV verification failed')

    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    print(PASS_MARKER, flush=True)
    print('FINAL_RESULT=PASS', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--preflight', action='store_true')
    group.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if args.preflight:
        preflight()
    else:
        formal_run()


if __name__ == '__main__':
    main()
