"""Collect exactly 10,000 Stage2-eligible unconditional ScafDPO64 S0 samples."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

import rfm.llm_sampling.scafdpo64_flowllm_common as common


TARGET = 10_000
SEED = 0
TEMPERATURE = 0.7
TOP_P = 0.9
MAX_NEW_TOKENS = 512
DEFAULT_BATCH_SIZE = 64


def paths(explicit_root: Path | None = None) -> tuple[Path, Path, Path]:
    root = explicit_root or Path(
        os.environ.get("SCAFDPO64_EVAL_ROOT", "/yourpath")
    )
    return root, root / "unconditional_10000.sqlite", root / "llm_initial_10000.csv"


def connect(database: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(database, timeout=60)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=FULL")
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS samples (
            sample_id INTEGER PRIMARY KEY,
            attempt_id INTEGER NOT NULL UNIQUE,
            generation_seed INTEGER,
            num_atoms INTEGER NOT NULL,
            formula TEXT NOT NULL,
            scaffold TEXT NOT NULL,
            raw_scaffold TEXT,
            canonical_scaffold TEXT,
            parsed_composition_json TEXT,
            prompt_sha256 TEXT,
            tokenizer_sha256 TEXT,
            policy_role TEXT,
            policy_adapter_sha256 TEXT,
            cif TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS rejections (
            attempt_id INTEGER PRIMARY KEY,
            failure_type TEXT NOT NULL,
            error TEXT,
            scaffold TEXT
        )
        """
    )
    connection.execute("CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value INTEGER NOT NULL)")
    connection.execute(
        "CREATE TABLE IF NOT EXISTS run_contract (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS generation_batches (
            batch_start_attempt_id INTEGER PRIMARY KEY,
            batch_end_attempt_id INTEGER NOT NULL,
            generation_seed INTEGER NOT NULL,
            requested_batch_size INTEGER NOT NULL,
            effective_batch_size INTEGER NOT NULL
        )
        """
    )
    connection.execute("INSERT OR IGNORE INTO state(key,value) VALUES('attempts',0)")
    existing_columns = {
        str(row[1]) for row in connection.execute("PRAGMA table_info(samples)").fetchall()
    }
    migrations = {
        "generation_seed": "INTEGER",
        "raw_scaffold": "TEXT",
        "canonical_scaffold": "TEXT",
        "parsed_composition_json": "TEXT",
        "prompt_sha256": "TEXT",
        "tokenizer_sha256": "TEXT",
        "policy_role": "TEXT",
        "policy_adapter_sha256": "TEXT",
    }
    for name, sql_type in migrations.items():
        if name not in existing_columns:
            connection.execute(f"ALTER TABLE samples ADD COLUMN {name} {sql_type}")
    incomplete_provenance = int(
        connection.execute(
            """
            SELECT COUNT(*) FROM samples
            WHERE generation_seed IS NULL
               OR raw_scaffold IS NULL
               OR canonical_scaffold IS NULL
               OR parsed_composition_json IS NULL
               OR prompt_sha256 IS NULL
               OR tokenizer_sha256 IS NULL
               OR policy_role IS NULL
               OR policy_adapter_sha256 IS NULL
            """
        ).fetchone()[0]
    )
    if incomplete_provenance:
        raise RuntimeError(
            "existing evaluation database predates required per-sample provenance; "
            "use a new run root instead of mixing schemas"
        )
    connection.commit()
    return connection


def attempt_count(connection: sqlite3.Connection) -> int:
    return int(connection.execute("SELECT value FROM state WHERE key='attempts'").fetchone()[0])


def accepted_count(connection: sqlite3.Connection) -> int:
    return int(connection.execute("SELECT COUNT(*) FROM samples").fetchone()[0])


def planned_batch_size(
    accepted: int,
    attempts: int,
    requested_batch_size: int,
    max_generation_attempts: int,
) -> int:
    """Return a batch that cannot overrun the target or attempt budget."""

    return min(
        int(requested_batch_size),
        TARGET - int(accepted),
        int(max_generation_attempts) - int(attempts),
    )


def generate_attempt_batch(
    model: Any,
    tokenizer: Any,
    frozen_prompt: str,
    sample_module: Any,
    attempt_start: int,
    batch_size: int,
) -> tuple[list[str], int]:
    """Generate one deterministic batch, halving only when CUDA runs out of memory."""

    import torch

    current_batch_size = int(batch_size)
    batch_seed = int(
        sample_module.indexed_generation_seed(SEED, attempt_start, TEMPERATURE)
    )
    while True:
        common.seed_everything(batch_seed)
        try:
            scaffolds = common.generate_scaffolds(
                model,
                tokenizer,
                [frozen_prompt] * current_batch_size,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                max_new_tokens=MAX_NEW_TOKENS,
            )
            if len(scaffolds) != current_batch_size:
                raise RuntimeError(
                    "unconditional generation batch cardinality mismatch: "
                    f"{len(scaffolds)} != {current_batch_size}"
                )
            return scaffolds, batch_seed
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() or current_batch_size == 1:
                raise
            reduced = max(1, current_batch_size // 2)
            print(
                "LLM_CUDA_OOM_BACKOFF "
                f"attempt_start={attempt_start} from={current_batch_size} to={reduced}",
                flush=True,
            )
            current_batch_size = reduced
            torch.cuda.empty_cache()


def pin_run_contract(
    connection: sqlite3.Connection,
    model_audit: dict[str, Any],
    requested_batch_size: int,
) -> None:
    hashes = model_audit["assets"]["hashes"]
    contract = {
        "schema": "scafdpo64_flowllm_eval_run_contract_v2",
        "target": TARGET,
        "sampling": {
            "seed": SEED,
            "seed_mode": (
                "ScafVPA indexed_generation_seed(master_seed, batch_start_attempt_id, "
                "temperature)"
            ),
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "max_new_tokens": MAX_NEW_TOKENS,
            "requested_batch_size": int(requested_batch_size),
            "cuda_oom_policy": "halve current batch until success or batch_size=1",
            "transaction_boundary": "one generated batch",
        },
        "eligibility": {
            "definition": "ScafVPA Stage2 dataset-ready plus FlowMM Niggli lattice domain",
            "min_atomic_number": 1,
            "max_atomic_number_exclusive": 100,
            "min_natoms": 1,
            "max_natoms_source": "frozen SFT meta max_natoms_train",
        },
        "model_and_contract_hashes": hashes,
        "policy": {
            "role": model_audit["policy_role"],
            "adapter_path": model_audit["policy_adapter_path"],
            "policy_adapter_sha256": model_audit["policy_adapter_sha256"],
        },
        "implementation_files": {
            "eval_generator": common.sha256_file(Path(__file__).resolve()),
            "common": common.sha256_file(Path(common.__file__).resolve()),
        },
    }
    canonical = json.dumps(contract, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    existing = connection.execute(
        "SELECT value FROM run_contract WHERE key='contract_json'"
    ).fetchone()
    attempts = attempt_count(connection)
    if existing is None:
        if attempts:
            raise RuntimeError(
                "existing evaluation database has attempts but no frozen run contract; "
                "use a new run root"
            )
        connection.execute(
            "INSERT INTO run_contract(key,value) VALUES('contract_json',?)", (canonical,)
        )
        connection.commit()
    elif existing[0] != canonical:
        raise RuntimeError("evaluation resume contract mismatch; refusing to mix assets or code")

    observed = connection.execute(
        "SELECT DISTINCT prompt_sha256,tokenizer_sha256,policy_role,policy_adapter_sha256 "
        "FROM samples"
    ).fetchall()
    expected = (
        hashes["prompt"],
        hashes["tokenizer_tree"],
        model_audit["policy_role"],
        model_audit["policy_adapter_sha256"],
    )
    if any(tuple(row) != expected for row in observed):
        raise RuntimeError("stored S0 per-sample provenance differs from the frozen run contract")


def export(connection: sqlite3.Connection, destination: Path) -> None:
    frame = pd.read_sql_query(
        """
        SELECT sample_id, attempt_id, generation_seed, num_atoms, formula,
               raw_scaffold, canonical_scaffold, parsed_composition_json,
               prompt_sha256, tokenizer_sha256, policy_role,
               policy_adapter_sha256, cif
        FROM samples ORDER BY sample_id
        """,
        connection,
    )
    if len(frame) != TARGET or frame["sample_id"].tolist() != list(range(TARGET)):
        raise RuntimeError("refusing to export: accepted sample set is not exactly sample_id 0..9999")
    temporary = destination.with_suffix(".csv.tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, destination)
    verified = pd.read_csv(destination)
    provenance_columns = [
        "generation_seed",
        "raw_scaffold",
        "canonical_scaffold",
        "parsed_composition_json",
        "prompt_sha256",
        "tokenizer_sha256",
        "policy_role",
        "policy_adapter_sha256",
    ]
    if (
        len(verified) != TARGET
        or verified["cif"].isna().any()
        or verified[provenance_columns].isna().any().any()
    ):
        raise RuntimeError("exported S0 CSV verification failed")


def summarize(
    connection: sqlite3.Connection,
    output: Path,
    model_audit: dict[str, Any],
    requested_batch_size: int,
) -> None:
    failures = Counter(
        row[0] for row in connection.execute("SELECT failure_type FROM rejections").fetchall()
    )
    attempts = attempt_count(connection)
    accepted = accepted_count(connection)
    batch_stats = connection.execute(
        """
        SELECT COUNT(*), MIN(effective_batch_size), MAX(effective_batch_size)
        FROM generation_batches
        """
    ).fetchone()
    report = {
        "schema": "scafdpo64_flowllm_eval_generation_v2",
        "policy": {
            "role": model_audit["policy_role"],
            "adapter_path": model_audit["policy_adapter_path"],
            "policy_adapter_sha256": model_audit["policy_adapter_sha256"],
        },
        "accepted_stage2_eligible": accepted,
        "generation_attempts": attempts,
        "acceptance_rate": accepted / attempts if attempts else None,
        "failure_taxonomy": dict(sorted(failures.items())),
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "seed": SEED,
        "seed_mode": (
            "ScafVPA indexed_generation_seed(master_seed, batch_start_attempt_id, temperature)"
        ),
        "requested_batch_size": int(requested_batch_size),
        "cuda_oom_policy": "halve current batch until success or batch_size=1",
        "committed_batches": int(batch_stats[0]),
        "effective_batch_size_min": int(batch_stats[1]) if batch_stats[1] is not None else None,
        "effective_batch_size_max": int(batch_stats[2]) if batch_stats[2] is not None else None,
        "max_new_tokens": MAX_NEW_TOKENS,
        "model_and_contract_audit": model_audit,
    }
    common.json_dump_atomic(output, report)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-generation-attempts", type=int, default=200_000)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--eval-root", type=Path)
    parser.add_argument(
        "--policy-role",
        choices=common.POLICY_ROLES,
        required=True,
    )
    parser.add_argument("--adapter-path", type=Path)
    args = parser.parse_args()
    if args.max_generation_attempts < TARGET:
        parser.error("--max-generation-attempts must be at least 10000")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    default_round = "round0" if args.policy_role == "sft_round0" else "fresh"
    expected_eval_root = (common.DEFAULT_RUN_ROOT / default_round / "eval").resolve()
    if args.eval_root is not None and args.eval_root.resolve() != expected_eval_root:
        raise ValueError(
            f"{args.policy_role} eval root must be {expected_eval_root}, got {args.eval_root.resolve()}"
        )
    root, database, csv_path = paths(
        expected_eval_root
    )
    root.mkdir(parents=True, exist_ok=True)
    connection = connect(database)
    model, tokenizer, model_audit = common.load_model_and_tokenizer(
        args.policy_role,
        args.adapter_path,
    )
    pin_run_contract(connection, model_audit, args.batch_size)
    sample_module, _, _ = common._scaf_modules()
    frozen_prompt = model_audit["assets"]["prompt"]
    asset_hashes = model_audit["assets"]["hashes"]
    started = time.time()

    while accepted_count(connection) < TARGET:
        attempt_start = attempt_count(connection)
        accepted_start = accepted_count(connection)
        if attempt_start >= args.max_generation_attempts:
            summarize(
                connection,
                root / "generation_summary.json",
                model_audit,
                args.batch_size,
            )
            raise RuntimeError(
                f"max attempts exhausted with {accepted_start}/{TARGET} Stage2-eligible samples"
            )
        batch_count = planned_batch_size(
            accepted_start,
            attempt_start,
            args.batch_size,
            args.max_generation_attempts,
        )
        scaffolds, generation_seed = generate_attempt_batch(
            model,
            tokenizer,
            frozen_prompt,
            sample_module,
            attempt_start,
            batch_count,
        )
        for offset, scaffold in enumerate(scaffolds):
            attempt_id = attempt_start + offset
            try:
                record = common.evaluate_stage2_eligible(
                    scaffold,
                    attempt_id,
                    policy_role=args.policy_role,
                )
                if not record.get("stage2_interface_success"):
                    connection.execute(
                        "INSERT INTO rejections(attempt_id,failure_type,error,scaffold) VALUES(?,?,?,?)",
                        (
                            attempt_id,
                            str(record.get("failure_type", "stage2_ineligible")),
                            str(record.get("error", ""))[:4000],
                            scaffold,
                        ),
                    )
                    continue
                structure, canonical, parsed = common.decode_scaffold(scaffold)
                sample_id = accepted_count(connection)
                connection.execute(
                    """
                    INSERT INTO samples(
                        sample_id,attempt_id,generation_seed,num_atoms,formula,scaffold,
                        raw_scaffold,canonical_scaffold,parsed_composition_json,
                        prompt_sha256,tokenizer_sha256,policy_role,
                        policy_adapter_sha256,cif
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        sample_id,
                        attempt_id,
                        generation_seed,
                        len(structure),
                        str(structure.composition.reduced_formula),
                        canonical,
                        scaffold,
                        canonical,
                        json.dumps(parsed["global"]["counts"], ensure_ascii=False, sort_keys=True),
                        asset_hashes["prompt"],
                        asset_hashes["tokenizer_tree"],
                        args.policy_role,
                        model_audit["policy_adapter_sha256"],
                        structure.to(fmt="cif"),
                    ),
                )
            except Exception as exc:
                failure = "unknown"
                try:
                    failure = common.failure_key(exc)
                except Exception:
                    failure = type(exc).__name__
                connection.execute(
                    "INSERT INTO rejections(attempt_id,failure_type,error,scaffold) VALUES(?,?,?,?)",
                    (attempt_id, failure, repr(exc)[:4000], scaffold),
                )
        attempt_end = attempt_start + len(scaffolds)
        connection.execute(
            """
            INSERT INTO generation_batches(
                batch_start_attempt_id,batch_end_attempt_id,generation_seed,
                requested_batch_size,effective_batch_size
            ) VALUES(?,?,?,?,?)
            """,
            (
                attempt_start,
                attempt_end,
                generation_seed,
                batch_count,
                len(scaffolds),
            ),
        )
        connection.execute("UPDATE state SET value=? WHERE key='attempts'", (attempt_end,))
        connection.commit()
        print(
            f"accepted={accepted_count(connection)}/{TARGET} attempts={attempt_end} "
            f"batch={len(scaffolds)}",
            flush=True,
        )

    export(connection, csv_path)
    summarize(connection, root / "generation_summary.json", model_audit, args.batch_size)
    connection.close()
    print(f"elapsed_seconds={time.time() - started:.3f}", flush=True)
    print("SCAFDPO64_EVAL_GENERATION=PASS", flush=True)


if __name__ == "__main__":
    main()
