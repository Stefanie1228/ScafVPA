import argparse
import json
import os
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pymatgen.core import Structure, Lattice
from torch_geometric.data import Data, Batch

from rfm.structure_refinement.flowllm_rfm_numerics import nonfinite_output_sample_ids, periodic_collision_audit
from rfm.flow_network.eval_utils import register_omega_conf_resolvers, load_model


ROOT = Path("/yourpath")

DATA = ROOT

CACHE = (
    DATA
    / "llm_initial_10000_niggli.pt"
)

CKPT = Path("/yourpath")

DB = (
    DATA
    / "rfm_refined_10000.sqlite"
)

CSV = (
    DATA
    / "flowllm_refined_10000.csv"
)

PT = (
    DATA
    / "flowllm_refined_10000.pt"
)

NUM_STEPS = 250
ANTI_ANNEAL = 5.0
BATCH_SIZE = 256


def make_data(rec):
    atom_types = torch.as_tensor(
        rec["atomic_numbers"],
        dtype=torch.long,
    )

    frac = torch.as_tensor(
        rec["frac_coords"],
        dtype=torch.float32,
    )

    lengths = torch.as_tensor(
        rec["lengths"],
        dtype=torch.float32,
    ).reshape(1, 3)

    angles = torch.as_tensor(
        rec["angles"],
        dtype=torch.float32,
    ).reshape(1, 3)

    n = int(rec["num_atoms"])

    return Data(
        atom_types=atom_types,
        frac_coords=frac,
        lengths=lengths,
        angles=angles,

        atom_types_initial=
            atom_types.clone(),

        frac_coords_initial=
            frac.clone(),

        lengths_initial=
            lengths.clone(),

        angles_initial=
            angles.clone(),

        num_atoms=torch.tensor(
            [n],
            dtype=torch.long,
        ),

        num_nodes=n,
    )


def load_rfm():
    register_omega_conf_resolvers()

    cfg, model = load_model(
        CKPT
    )

    # Exact FlowLLM inference settings.
    cfg.integrate.num_steps = NUM_STEPS
    cfg.integrate.method = "euler"

    cfg.integrate.inference_anneal_slope = (
        ANTI_ANNEAL
    )

    cfg.integrate.inference_anneal_offset = 0.0

    cfg.integrate.inference_anneal_types = False
    cfg.integrate.inference_anneal_coords = True
    cfg.integrate.inference_anneal_lattice = False
    cfg.integrate.compute_traj_velo_norms = False

    model.cfg = cfg

    model.eval()

    checked_tensors = 0
    nonfinite_tensors = []
    for name, value in model.state_dict().items():
        if torch.is_tensor(value) and (value.is_floating_point() or value.is_complex()):
            checked_tensors += 1
            if not torch.isfinite(value).all().item():
                nonfinite_tensors.append(name)
    if nonfinite_tensors:
        raise RuntimeError(
            "RFM checkpoint contains non-finite tensors: "
            f"{nonfinite_tensors[:20]}"
        )
    print(
        f"RFM_MODEL_FINITE_AUDIT=PASS tensors={checked_tensors}",
        flush=True,
    )

    model.to("cuda:0")

    return cfg, model


def refine_records(model, records):
    data_list = [
        make_data(x)
        for x in records
    ]

    batch = Batch.from_data_list(
        data_list
    ).to("cuda:0")

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.time()

    with torch.no_grad():
        out = model.compute_reconstruction(
            batch,
            num_steps=NUM_STEPS,
        )

    torch.cuda.synchronize()

    elapsed = time.time() - t0

    frac = (
        out["frac_coords"]
        .detach()
        .cpu()
        .numpy()
    )

    lattices = (
        out["lattices"]
        .detach()
        .cpu()
        .numpy()
    )

    nonfinite = nonfinite_output_sample_ids(
        records,
        frac,
        lattices,
    )
    if nonfinite["frac_sample_ids"] or nonfinite["lattice_sample_ids"]:
        raise RuntimeError(
            "RFM produced non-finite output: "
            f"frac_sample_ids={nonfinite['frac_sample_ids'][:50]} "
            f"lattice_sample_ids={nonfinite['lattice_sample_ids'][:50]}"
        )

    results = []

    cursor = 0

    for j, rec in enumerate(records):
        n = int(rec["num_atoms"])

        f = (
            frac[cursor:cursor+n]
            % 1.0
        )

        cursor += n

        lattice = lattices[j]

        det = float(
            np.linalg.det(lattice)
        )

        if (
            not np.isfinite(det)
            or abs(det) < 1e-8
        ):
            raise RuntimeError(
                f"sample_id={rec['sample_id']}: "
                f"invalid lattice determinant={det}"
            )

        s = Structure(
            lattice=Lattice(lattice),
            species=[
                int(z)
                for z
                in rec["atomic_numbers"]
            ],
            coords=f,
            coords_are_cartesian=False,
        )

        cif = s.to(fmt="cif")

        # Serialization round-trip.
        s2 = Structure.from_str(
            cif,
            fmt="cif",
        )

        if len(s2) != n:
            raise RuntimeError(
                f"sample_id={rec['sample_id']}: "
                "CIF round-trip atom mismatch"
            )

        results.append(
            {
                "sample_id":
                    int(rec["sample_id"]),

                "num_atoms": n,

                "formula":
                    s.composition.reduced_formula,

                "cif_initial_niggli":
                    rec["cif_niggli"],

                "cif_refined": cif,

                "atomic_numbers":
                    np.asarray(
                        rec["atomic_numbers"],
                        dtype=np.int64,
                    ),

                "frac_coords":
                    np.asarray(
                        f,
                        dtype=np.float64,
                    ),

                "lattice":
                    np.asarray(
                        lattice,
                        dtype=np.float64,
                    ),

                "elapsed_batch_sec":
                    float(elapsed),
            }
        )

    if cursor != len(frac):
        raise RuntimeError(
            "RFM output atom accounting mismatch"
        )

    return results


def init_db():
    con = sqlite3.connect(
        DB,
        timeout=60,
    )

    con.execute("""
        CREATE TABLE IF NOT EXISTS refined (
            sample_id INTEGER PRIMARY KEY,
            num_atoms INTEGER NOT NULL,
            formula TEXT NOT NULL,
            cif_initial_niggli TEXT NOT NULL,
            cif_refined TEXT NOT NULL,
            atomic_numbers_json TEXT NOT NULL,
            frac_coords_json TEXT NOT NULL,
            lattice_json TEXT NOT NULL
        )
    """)

    con.commit()

    integrity = con.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0]

    if integrity != "ok":
        raise RuntimeError(
            f"SQLite integrity={integrity}"
        )

    return con


def store(con, rows):
    for r in rows:
        con.execute(
            """
            INSERT OR REPLACE INTO refined(
                sample_id,
                num_atoms,
                formula,
                cif_initial_niggli,
                cif_refined,
                atomic_numbers_json,
                frac_coords_json,
                lattice_json
            )
            VALUES(?,?,?,?,?,?,?,?)
            """,
            (
                r["sample_id"],
                r["num_atoms"],
                r["formula"],
                r["cif_initial_niggli"],
                r["cif_refined"],
                json.dumps(
                    r["atomic_numbers"].tolist()
                ),
                json.dumps(
                    r["frac_coords"].tolist()
                ),
                json.dumps(
                    r["lattice"].tolist()
                ),
            ),
        )

    con.commit()


def preflight():
    records = torch.load(
        CACHE,
        map_location="cpu",
    )

    assert len(records) == 10000

    full_collision_audit = periodic_collision_audit(records)
    print(
        "RFM_ZERO_DISTANCE_AUDIT scope=full "
        f"rows={full_collision_audit['row_count']} "
        f"pairs={full_collision_audit['pair_count']} "
        f"sample_ids={full_collision_audit['sample_ids']}",
        flush=True,
    )

    # Test the exact active production batch size on the
    # largest structures.
    selected = sorted(
        records,
        key=lambda x:
            int(x["num_atoms"]),
        reverse=True,
    )[:BATCH_SIZE]

    selected_collision_audit = periodic_collision_audit(selected)
    print(
        "RFM_ZERO_DISTANCE_AUDIT scope=preflight "
        f"rows={selected_collision_audit['row_count']} "
        f"pairs={selected_collision_audit['pair_count']} "
        f"sample_ids={selected_collision_audit['sample_ids']}",
        flush=True,
    )

    print(
        "PREFLIGHT_ATOM_RANGE =",
        min(x["num_atoms"] for x in selected),
        max(x["num_atoms"] for x in selected),
        flush=True,
    )

    cfg, model = load_rfm()

    rows = refine_records(
        model,
        selected,
    )

    assert len(rows) == BATCH_SIZE

    peak_alloc = (
        torch.cuda.max_memory_allocated()
        / 1024**3
    )

    peak_reserved = (
        torch.cuda.max_memory_reserved()
        / 1024**3
    )

    print(
        f"RFM_250STEP_BATCH{BATCH_SIZE}_PREFLIGHT=PASS "
        f"rows={len(rows)} "
        f"peak_alloc_GiB={peak_alloc:.2f} "
        f"peak_reserved_GiB={peak_reserved:.2f}",
        flush=True,
    )


def export(con):
    count = con.execute(
        "SELECT COUNT(*) FROM refined"
    ).fetchone()[0]

    if count != 10000:
        raise RuntimeError(
            f"refined rows={count}, expected 10000"
        )

    rows = con.execute(
        """
        SELECT
            sample_id,
            num_atoms,
            formula,
            cif_initial_niggli,
            cif_refined,
            atomic_numbers_json,
            frac_coords_json,
            lattice_json
        FROM refined
        ORDER BY sample_id
        """
    ).fetchall()

    csv_rows = []
    pt_rows = []

    for row in rows:
        (
            sid,
            n,
            formula,
            cif0,
            cif1,
            az,
            fc,
            lm,
        ) = row

        atomic_numbers = np.asarray(
            json.loads(az),
            dtype=np.int64,
        )

        frac_coords = np.asarray(
            json.loads(fc),
            dtype=np.float64,
        )

        lattice = np.asarray(
            json.loads(lm),
            dtype=np.float64,
        )

        # Full 10k final verification.
        s = Structure.from_str(
            cif1,
            fmt="cif",
        )

        if len(s) != n:
            raise RuntimeError(
                f"sample_id={sid}: "
                "final CIF verification failed"
            )

        csv_rows.append(
            {
                "sample_id": sid,
                "num_atoms": n,
                "formula": formula,
                "cif_initial_niggli": cif0,
                "cif_refined": cif1,
            }
        )

        pt_rows.append(
            {
                "sample_id": sid,
                "num_atoms": n,
                "formula": formula,
                "atomic_numbers":
                    atomic_numbers,
                "frac_coords":
                    frac_coords,
                "lattice":
                    lattice,
                "cif_refined":
                    cif1,
            }
        )

    df = pd.DataFrame(
        csv_rows
    )

    csv_tmp = Path(
        str(CSV) + ".tmp"
    )

    df.to_csv(
        csv_tmp,
        index=False,
    )

    os.replace(
        csv_tmp,
        CSV,
    )

    pt_tmp = Path(
        str(PT) + ".tmp"
    )

    torch.save(
        pt_rows,
        pt_tmp,
    )

    os.replace(
        pt_tmp,
        PT,
    )

    print(
        f"RFM_EXPORT_VERIFY=PASS "
        f"rows={len(df)} "
        f"csv={CSV} "
        f"pt={PT}",
        flush=True,
    )


def run():
    records = torch.load(
        CACHE,
        map_location="cpu",
    )

    if len(records) != 10000:
        raise RuntimeError(
            "Niggli cache must contain 10000 rows"
        )

    collision_audit = periodic_collision_audit(records)
    print(
        "RFM_ZERO_DISTANCE_AUDIT scope=formal "
        f"rows={collision_audit['row_count']} "
        f"pairs={collision_audit['pair_count']} "
        f"sample_ids={collision_audit['sample_ids']}",
        flush=True,
    )

    con = init_db()

    done = {
        int(x[0])
        for x in con.execute(
            "SELECT sample_id FROM refined"
        ).fetchall()
    }

    print(
        f"RESUME refined={len(done)}/10000",
        flush=True,
    )

    remaining = [
        r for r in records
        if int(r["sample_id"])
        not in done
    ]

    # Bucketing by atom count reduces padding and
    # gives more predictable memory consumption.
    remaining.sort(
        key=lambda x:
            (
                int(x["num_atoms"]),
                int(x["sample_id"]),
            )
    )

    if not remaining:
        export(con)
        print("RFM_REFINEMENT=PASS")
        print("FINAL_RESULT=PASS")
        return

    cfg, model = load_rfm()

    current_bs = BATCH_SIZE

    processed = len(done)

    while remaining:
        bs = min(
            current_bs,
            len(remaining),
        )

        chunk = remaining[:bs]

        try:
            rows = refine_records(
                model,
                chunk,
            )

        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()

            if current_bs <= 1:
                raise

            current_bs = max(
                1,
                current_bs // 2,
            )

            print(
                f"CUDA_OOM_BATCH_REDUCE "
                f"new_batch={current_bs}",
                flush=True,
            )

            continue

        store(
            con,
            rows,
        )

        del remaining[:bs]

        processed += len(rows)

        free,total = (
            torch.cuda.mem_get_info()
        )

        print(
            f"refined={processed}/10000 "
            f"batch={current_bs} "
            f"gpu_free_GiB="
            f"{free/1024**3:.2f}",
            flush=True,
        )

    export(con)

    con.close()

    print("RFM_REFINEMENT=PASS")
    print("FINAL_RESULT=PASS")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--preflight",
        action="store_true",
    )

    args = parser.parse_args()

    if args.preflight:
        preflight()
    else:
        run()


if __name__ == "__main__":
    main()
