from __future__ import annotations
import json, math, multiprocessing as mp, os, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT=Path("/yourpath"); DATA=ROOT
S0=DATA/'llm_initial_10000_niggli.pt'; S1=DATA/'flowllm_refined_10000.pt'
OUT=DATA/'flowllm_scafvpa_dpo_v3_64bin_repair_metrics.csv'
SUM=DATA/'flowllm_scafvpa_dpo_v3_64bin_repair_summary.json'

SC=Path(os.environ.get('FLOWLLM_SCAF_METRIC_CODE','/yourpath'))
sys.path.insert(0,str(SC))
RUN=Path("/yourpath")
SCALER=RUN/'group_scaler_contract_64bin_origin_v3.json'
PREF=RUN/'group_preference_contract_64bin_origin_v3.json'
BASE=Path("/yourpath")

from shared.runtime_support.dpo_candidate_io import read_json, stable_json_sha256
from shared.repair_metrics.dpo_v2_metrics import combined_c_metric_v2, geometry_gate_v2, metric_contract_v2, raw_structure_difference_v2
from shared.generation_evaluation.dpo_v3_analysis import summarize_rollout_v3
if os.environ.get('FLOWLLM_SCAF_METRIC_VARIANT','64bin') == '64bin':
    from diffusion.preference_mining.dpo_v3_64bin_origin import _verify_implementation_manifest
    from shared.runtime_support.scafvpa_64bin_contract import validate_64bin_sft_assets
else:
    _verify_implementation_manifest = None
    validate_64bin_sft_assets = None

RESULT_SCHEMA='flowllm_scafvpa_dpo_v3_64bin_repair_baseline_v1'
COMPARISON_TARGET='ScafVPA completed DPO_V3 Origin-only coord_bins=64'
PASS_MARKER='FLOWLLM_SCAFVPA_DPO_V3_64BIN_REPAIR=PASS'

N=10000
WORKERS=min(12,max(1,(os.cpu_count() or 2)-2))


def tload(p):
    try:
        return torch.load(p,map_location='cpu',weights_only=False)
    except TypeError:
        return torch.load(p,map_location='cpu')


def pay(r):
    from pymatgen.core import Element
    return {
        'species':[
            Element.from_Z(int(z)).symbol
            for z in np.asarray(r['atomic_numbers'])
        ],
        'frac_coords':
            np.asarray(r['frac_coords'],float).tolist(),
        'lattice_matrix':
            np.asarray(r['lattice'],float).tolist(),
    }


def contracts():
    bins=validate_64bin_sft_assets()['bin_counts']
    expected={
        'coord_bins':64,
        'ratio_bins':16,
        'volume_bins':32,
    }
    if bins!=expected:
        raise RuntimeError(
            f'bin contract mismatch: {bins}'
        )

    impl=_verify_implementation_manifest()

    sc=read_json(SCALER)
    pr=read_json(PREF)
    base=read_json(BASE)

    if (
        sc.get('schema')
        !='scafvpa_group_scaler_contract_v3'
        or sc.get('experiment')!='origin_D7'
        or sc.get('fit_split')!='train'
    ):
        raise RuntimeError(
            'wrong frozen V3 scaler'
        )

    if (
        sc.get('weights')!={'dX':0.5,'dG':0.5}
        or float(sc.get('normalization_clip',-1))!=2.0
    ):
        raise RuntimeError(
            'wrong C contract'
        )

    comps=sc.get('components',{})

    for k,u in [
        ('dX01','angstrom'),
        ('dG01','dimensionless'),
    ]:
        c=comps.get(k,{})
        if (
            c.get('unit')!=u
            or float(c.get('percentile',-1))!=95
            or c.get('method')!='linear'
            or float(c.get('scale',0))<=0
        ):
            raise RuntimeError(
                f'wrong {k} scaler'
            )

    h=stable_json_sha256({
        k:v for k,v in sc.items()
        if k!='group_scaler_contract_sha256'
    })

    if h!=sc.get('group_scaler_contract_sha256'):
        raise RuntimeError(
            'scaler SHA mismatch'
        )

    if (
        pr.get('schema')
        !='scafvpa_group_preference_contract_v3'
        or pr.get('experiment')!='origin_D7'
    ):
        raise RuntimeError(
            'wrong V3 preference contract'
        )

    q25=pr.get('repair_tiers',{}).get('q25')

    if (
        not isinstance(q25,(int,float))
        or not math.isfinite(float(q25))
    ):
        raise RuntimeError(
            'invalid q25'
        )

    if (
        stable_json_sha256(
            base.get('metric_contract')
        )
        != stable_json_sha256(
            metric_contract_v2()
        )
    ):
        raise RuntimeError(
            'live metric code differs '
            'from frozen contract'
        )

    print(
        'SCAFVPA_CONTRACT=PASS '
        f'bins={bins} '
        f'sX_A={comps["dX01"]["scale"]} '
        f'sG={comps["dG01"]["scale"]}',
        flush=True,
    )

    return sc,pr,base,impl


def pairs():
    from pymatgen.core import Lattice

    if not S0.is_file() or not S1.is_file():
        raise FileNotFoundError(
            'FlowLLM S0/S1 PT missing'
        )

    a=tload(S0)
    b=tload(S1)

    if (
        not isinstance(a,list)
        or not isinstance(b,list)
        or len(a)!=N
        or len(b)!=N
    ):
        raise RuntimeError(
            'S0/S1 must each have 10000 rows'
        )

    a={int(x['sample_id']):x for x in a}
    b={int(x['sample_id']):x for x in b}

    if (
        set(a)!=set(range(N))
        or set(b)!=set(range(N))
    ):
        raise RuntimeError(
            'sample IDs must be 0..9999'
        )

    max_error=0.0

    for i in range(N):
        x,y=a[i],b[i]

        z0=np.asarray(x['atomic_numbers'])
        z1=np.asarray(y['atomic_numbers'])

        if not np.array_equal(z0,z1):
            raise RuntimeError(
                f'{i}: atom order/species changed'
            )

        f0=np.asarray(x['frac_coords'],float)
        f1=np.asarray(y['frac_coords'],float)
        L0=np.asarray(x['lattice'],float)
        L1=np.asarray(y['lattice'],float)

        if (
            f0.shape!=f1.shape
            or f0.shape!=(len(z0),3)
            or L0.shape!=(3,3)
            or L1.shape!=(3,3)
        ):
            raise RuntimeError(
                f'{i}: shape mismatch'
            )

        if not all(
            np.isfinite(v).all()
            for v in (f0,f1,L0,L1)
        ):
            raise RuntimeError(
                f'{i}: nonfinite data'
            )

        params=np.r_[
            np.asarray(x['lengths'],float),
            np.asarray(x['angles'],float),
        ]

        canonical=np.asarray(
            Lattice.from_parameters(
                *params
            ).matrix
        )

        error=float(np.max(np.abs(
            L0@L0.T
            - canonical@canonical.T
        )))

        max_error=max(
            max_error,
            error,
        )

        if error>2e-5:
            raise RuntimeError(
                f'{i}: S0 basis Gram mismatch '
                f'{error}'
            )

    print(
        'FLOWLLM_PAIR_CONTRACT=PASS '
        'rows=10000 '
        f'max_gram_error={max_error:.3e}',
        flush=True,
    )

    return (
        [a[i] for i in range(N)],
        [b[i] for i in range(N)],
    )


def selftest(sc):
    L=np.array([
        [4.,0,0],
        [.8,4.4,0],
        [.3,.5,5.1],
    ])

    f=np.array([
        [.1,.2,.3],
        [.7,.8,.9],
    ])

    g=np.mod(
        f+np.array([.2,-.3,.1]),
        1,
    )

    x={
        'species':['Si','Si'],
        'frac_coords':f.tolist(),
        'lattice_matrix':L.tolist(),
    }

    y={
        'species':['Si','Si'],
        'frac_coords':g.tolist(),
        'lattice_matrix':L.tolist(),
    }

    raw=raw_structure_difference_v2(
        x,
        y,
        candidate_id='selftest',
        basis_contract={
            'status':'preserved',
            'source':'selftest',
        },
        source_stage='S0',
        hungarian_audit=False,
    )

    C=combined_c_metric_v2(
        raw,
        displacement_scale=
            sc['components']['dX01'],
        gram_scale=
            sc['components']['dG01'],
    )

    if (
        raw['dX']>=1e-9
        or raw['dG']>=1e-12
        or abs(C)>=1e-12
    ):
        raise RuntimeError(
            f'kernel selftest failed: '
            f'{raw}, C={C}'
        )

    print(
        'SCAFVPA_KERNEL_SELFTEST=PASS',
        flush=True,
    )


def one(task):
    i,a,b,parser_contract,vpa=task

    out={
        'sample_id':i,
        'num_atoms':int(a['num_atoms']),
        's0_geometry_gate_pass':False,
        's1_geometry_gate_pass':False,
        'c01_raw_computable':False,
        'c01_normalized_valid':False,
        'dX01_A':None,
        'dG01':None,
        'c01':None,
        'translation_solver':None,
        'error':None,
    }

    try:
        x=pay(a)
        y=pay(b)

        gx=geometry_gate_v2(
            x,
            parser_contract=parser_contract,
            mp20_vpa_range=vpa,
        )

        gy=geometry_gate_v2(
            y,
            parser_contract=parser_contract,
            mp20_vpa_range=vpa,
        )

        out['s0_geometry_gate_pass']=bool(
            gx['physical_geometry_gate_pass']
        )

        out['s1_geometry_gate_pass']=bool(
            gy['physical_geometry_gate_pass']
        )

        out['s0_failure_flags']=';'.join(
            gx.get('failure_flags',[])
        )

        out['s1_failure_flags']=';'.join(
            gy.get('failure_flags',[])
        )

        if not (
            out['s0_geometry_gate_pass']
            and out['s1_geometry_gate_pass']
        ):
            return out

        raw=raw_structure_difference_v2(
            x,
            y,
            candidate_id=f'flowllm-{i}',
            basis_contract={
                'status':'preserved',
                'source':(
                    'FlowLLM fixed atom index/species '
                    'and same ordered lattice-parameter '
                    'coordinates'
                ),
            },
            source_stage='S0',
            hungarian_audit=False,
        )

        out.update(
            c01_raw_computable=True,
            dX01_A=float(raw['dX']),
            dG01=float(raw['dG']),
            translation_solver=
                str(raw['translation_solver']),
        )

        return out

    except Exception as exc:
        out['error']=(
            f'{type(exc).__name__}: {exc}'
        )
        return out


def main():
    sc,pr,base,impl=contracts()

    selftest(sc)

    s0,s1=pairs()

    parser_contract=(
        base['parser_geometry_contract']
    )

    v=base[
        'mp20_volume_per_atom_domain_support_A3'
    ]

    vpa=(
        float(v['min']),
        float(v['max']),
    )

    largest=max(
        range(N),
        key=lambda i:
            int(s0[i]['num_atoms']),
    )

    for i in sorted({0,largest}):
        row=one((
            i,
            s0[i],
            s1[i],
            parser_contract,
            vpa,
        ))

        if row['error']:
            raise RuntimeError(
                f'real preflight {i}: '
                f'{row["error"]}'
            )

        print(
            f'REAL_PREFLIGHT sample={i} '
            f'gates='
            f'{row["s0_geometry_gate_pass"]}/'
            f'{row["s1_geometry_gate_pass"]} '
            f'dX={row["dX01_A"]} '
            f'dG={row["dG01"]}',
            flush=True,
        )

    rows=[]

    tasks=[
        (
            i,
            s0[i],
            s1[i],
            parser_contract,
            vpa,
        )
        for i in range(N)
    ]

    with ProcessPoolExecutor(
        max_workers=WORKERS,
        mp_context=mp.get_context('fork'),
    ) as executor:

        for n,row in enumerate(
            executor.map(
                one,
                tasks,
                chunksize=16,
            ),
            1,
        ):
            rows.append(row)

            if n%250==0 or n==N:
                print(
                    f'FLOWLLM_REPAIR={n}/10000 '
                    f'valid='
                    f'{sum(x["c01_raw_computable"] for x in rows)} '
                    f'errors='
                    f'{sum(bool(x["error"]) for x in rows)}',
                    flush=True,
                )

    bad=[
        row
        for row in rows
        if row['error']
    ]

    if bad:
        raise RuntimeError(
            f'{len(bad)} unexpected '
            f'exact-kernel errors; '
            f'first={bad[:5]}'
        )

    components=sc['components']

    for row in rows:
        if row['c01_raw_computable']:
            row['c01']=float(
                combined_c_metric_v2(
                    {
                        'dX':row['dX01_A'],
                        'dG':row['dG01'],
                    },
                    displacement_scale=
                        components['dX01'],
                    gram_scale=
                        components['dG01'],
                )
            )

            row[
                'c01_normalized_valid'
            ]=math.isfinite(
                row['c01']
            )

    rows.sort(
        key=lambda row:
            row['sample_id']
    )

    valid=[
        row
        for row in rows
        if row['c01_normalized_valid']
    ]

    if not valid:
        raise RuntimeError(
            'zero valid C01 rows'
        )

    analysis_rows=[
        {
            'parser_success':True,
            's1_available':True,
            's1_geometry_gate_pass':
                row['s1_geometry_gate_pass'],
            'c01_normalized_valid':
                row['c01_normalized_valid'],
            'c01':row['c01'],
            'dX01_A':row['dX01_A'],
            'dG01':row['dG01'],
            'c12_normalized_valid':False,
            'strict_relax_success':False,
        }
        for row in rows
    ]

    exact_summary=summarize_rollout_v3(
        analysis_rows,
        round0_q25=float(
            pr['repair_tiers']['q25']
        ),
    )

    headline={
        key:
            exact_summary[
                'conditional_repair_distributions'
            ][key]
        for key in (
            'dX01_A',
            'dG01',
            'c01',
        )
    }

    summary={
        'schema':
            RESULT_SCHEMA,

        'comparison_target':
            COMPARISON_TARGET,

        'n_generated':N,

        'units':{
            'dX01_A':'angstrom',
            'dG01':'dimensionless',
            'c01':'dimensionless',
        },

        'headline_scafvpa_v3':
            headline,

        'c01_valid_count':
            len(valid),

        'c01_valid_yield':
            len(valid)/N,

        'secondary_means_not_headline':{
            key:float(np.mean([
                row[key]
                for row in valid
            ]))
            for key in (
                'dX01_A',
                'dG01',
                'c01',
            )
        },

        'frozen_C01_scaler':{
            'path':str(SCALER),
            'sha256':
                sc[
                    'group_scaler_contract_sha256'
                ],
            'dX01':
                components['dX01'],
            'dG01':
                components['dG01'],
            'FlowLLM_refit_forbidden':
                True,
        },

        'implementation_sha256':
            impl['implementation_sha256'],

        'translation_solver_counts':
            dict(Counter(
                row['translation_solver']
                for row in valid
            )),
    }

    tmp=Path(str(OUT)+'.tmp')
    pd.DataFrame(
        rows
    ).to_csv(
        tmp,
        index=False,
    )
    os.replace(
        tmp,
        OUT,
    )

    tmp=Path(str(SUM)+'.tmp')
    tmp.write_text(
        json.dumps(
            summary,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
    os.replace(
        tmp,
        SUM,
    )

    if len(
        pd.read_csv(OUT)
    )!=N:
        raise RuntimeError(
            'output verification failed'
        )

    print(
        json.dumps(
            summary,
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )

    print(
        PASS_MARKER,
        flush=True,
    )

    print(
        'FINAL_RESULT=PASS',
        flush=True,
    )


if __name__=='__main__':
    main()
