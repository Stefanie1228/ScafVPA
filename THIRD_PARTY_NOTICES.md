# Third-party notices

ScafVPA incorporates or interfaces with prior research software. The notices
below preserve attribution, distinguish incorporated material from external
imports, and identify applicable licenses. The root LICENSE applies only to
original contributions that the project copyright holders are entitled to
license. It does not relicense any upstream material.

This inventory is based on the source snapshot supplied for release and the
upstream sources checked on 2026-11-27. Upstream links point to public source
repositories; exact historical revisions used by the project have not been
established except where a commit is explicitly identified below. File paths
refer to the reviewed snapshot. Existing source-level notices must be retained.

## FlowMM and FlowLLM

- Upstream: [facebookresearch/flowmm](https://github.com/facebookresearch/flowmm)
- Copyright (c) Meta Platforms, Inc. and affiliates.
- License: CC BY-NC 4.0, [upstream license](https://github.com/facebookresearch/flowmm/blob/main/LICENSE.md), [local legal text](licenses/FlowMM-LICENSE.md).
- Related work: *FlowMM: Generating Materials with Riemannian Flow Matching* and *FlowLLM: Flow Matching for Material Generation with Large Language Models as Base Distributions*.
- The local source includes the following files bearing Meta's copyright notice. They are retained as third-party or potentially adapted material; a notice alone does not establish an exact upstream revision or prove that every file came from FlowMM.

- `rfm/__init__.py`
- `rfm/atomic_types/__init__.py`
- `rfm/flow_geometry/__init__.py`
- `rfm/flow_geometry/manifold_getter.py`
- `rfm/flow_geometry/manifolds/__init__.py`
- `rfm/flow_geometry/manifolds/analog_bits.py`
- `rfm/flow_geometry/manifolds/euclidean.py`
- `rfm/flow_geometry/manifolds/flat_torus.py`
- `rfm/flow_geometry/manifolds/lattice_params.py`
- `rfm/flow_geometry/manifolds/masked.py`
- `rfm/flow_geometry/manifolds/null.py`
- `rfm/flow_geometry/manifolds/product.py`
- `rfm/flow_geometry/manifolds/simplex.py`
- `rfm/flow_geometry/manifolds/spd.py`
- `rfm/flow_geometry/vmap.py`
- `rfm/flow_network/__init__.py`
- `rfm/flow_network/arch.py`
- `rfm/flow_network/eval_utils.py`
- `rfm/flow_network/model_pl.py`
- `rfm/flow_network/solvers.py`
- `rfm/flow_network/standardize.py`
- `rfm/runtime_support/cfg_utils.py`
- `rfm/runtime_support/geometric_.py`

The local package organization differs from the upstream project (including
renamed module paths and local integration imports). Treat adapted portions as
modified and retain original notices and any previous change indications.
The exact per-file changes and upstream revisions require confirmation against
the development history before public release.

## Riemannian Flow Matching on General Geometries

- Upstream: [facebookresearch/riemannian-fm](https://github.com/facebookresearch/riemannian-fm)
- License: CC BY-NC 4.0, [upstream license](https://github.com/facebookresearch/riemannian-fm/blob/main/LICENSE), [local legal text](licenses/RiemannianFM-LICENSE).
- The reviewed snapshot imports `manifm`; it does not contain that package as a standalone directory. The import sites include:

- `rfm/flow_geometry/manifolds/product.py`
- `rfm/flow_geometry/manifolds/spd.py`
- `rfm/flow_network/model_pl.py`
- `rfm/flow_network/solvers.py`

If upstream source is subsequently bundled, preserve the upstream copyright,
license and required modification notices. External installation does not
transfer ownership of that software to ScafVPA.

## DiffCSP

- Upstream: [jiaor17/DiffCSP](https://github.com/jiaor17/DiffCSP)
- Copyright (c) 2023 Rui Jiao.
- License: MIT, [upstream license](https://github.com/jiaor17/DiffCSP/blob/main/LICENSE), [local license](licenses/DiffCSP-LICENSE).
- Related work: *Crystal Structure Prediction by Joint Equivariant Diffusion*.
- The local diffusion implementation contains analogous crystal diffusion and
  data-processing components. The exact extent of copied or adapted source and
  the historical upstream revision require confirmation. Preserve the MIT
  notice for all portions derived from DiffCSP. The reviewed snapshot also
  imports `diffcsp` in the following files:

- `rfm/flow_geometry/manifold_getter.py`
- `rfm/flow_geometry/manifolds/spd.py`
- `rfm/flow_network/arch.py`
- `rfm/flow_network/model_pl.py`
- `shared/generation_evaluation/eval_utils.py`

## Crystal-text-LLM and CDVAE

- Upstream: [facebookresearch/crystal-text-llm](https://github.com/facebookresearch/crystal-text-llm), [txie-93/cdvae](https://github.com/txie-93/cdvae).
- Local file: `rfm/generation_evaluation/eval_util.py`. The file retains the
  Facebook copyright notice and an MIT reference, and states that the following
  CDVAE code was taken without modification. The upstream crystal-text-llm
  `eval_util.py` has the matching header and opening constants.
- Copyright (c) Facebook, Inc. and its affiliates.
- CDVAE copyright (c) 2021 Tian Xie, Xiang Fu.
- CDVAE: MIT, [local license](licenses/CDVAE-LICENSE), [upstream license](https://github.com/txie-93/cdvae/blob/main/LICENSE).
- Crystal-text-LLM: repository-level CC BY-NC 4.0 with separately licensed portions, [upstream license](https://github.com/facebookresearch/crystal-text-llm/blob/main/LICENSE.md), [local legal text](licenses/CrystalTextLLM-LICENSE.md). Its file-level MIT header points to a root license that currently contains CC BY-NC 4.0. The CDVAE MIT grant remains applicable to CDVAE material. Confirm the licensing of any distinct Facebook-authored material in this file before public redistribution; do not assume the contradictory header grants additional rights.

## pymatgen

- Upstream: [materialsproject/pymatgen](https://github.com/materialsproject/pymatgen).
- Copyright (c) 2011-2012 MIT & The Regents of the University of California, through Lawrence Berkeley National Laboratory.
- License: MIT. [License at cited revision](https://github.com/materialsproject/pymatgen/blob/b789d74639aa851d7e5ee427a765d9fd5a8d1079/LICENSE.rst), [local license](licenses/pymatgen-LICENSE.rst).
- `diffusion/structure_refinement/data_utils.py` references the upstream
  `pymatgen/util/num.py` and `pymatgen/core/lattice.py` at commit
  `b789d74639aa851d7e5ee427a765d9fd5a8d1079`. Retain the MIT notice for any
  copied or adapted portions.

## Score SDE

- Upstream: [yang-song/score_sde](https://github.com/yang-song/score_sde), [sampling.py](https://github.com/yang-song/score_sde/blob/main/sampling.py).
- Copyright 2020 The Google Research Authors.
- License: Apache License 2.0, [upstream license](https://github.com/yang-song/score_sde/blob/main/LICENSE), [local license](licenses/score_sde-LICENSE).
- `diffusion/structure_refinement/diffusion.py` identifies the upstream
  sampling code. The local implementation integrates crystal-specific sampling
  into its own model. If upstream code was copied or adapted, retain the
  upstream notices, add a prominent modification notice to the affected file,
  and include any applicable upstream NOTICE material.

## Simplex projection snippets

- Author: Mathieu Blondel.
- Sources: [projection_simplex.py](https://gist.github.com/mblondel/6f3b7aaad90606b98f71) (BSD, variant unspecified in the source) and [projection_simplex_vectorized.py](https://gist.github.com/mblondel/c99e575a5207c76a99d714e8c6e08e89) (BSD 3 clause).
- Local file: `rfm/flow_geometry/manifolds/simplex.py`, method `_project_to_z_simplex`.
- The local docstring identifies both sources. The implementation is adapted
  to PyTorch and batched tensor operations. Preserve author attribution and
  verify the exact BSD notice for the first snippet. The second snippet's
  stated BSD-3-Clause terms are available at https://opensource.org/license/bsd-3-clause.
  The gists do not display full copyright/license notices in their code headers;
  confirm the original required notice before redistributing the adaptations.

## Stack Overflow block-repeat algorithm

- Source: [Numpy-vectorized function to repeat blocks of consecutive elements](https://stackoverflow.com/questions/51154989/numpy-vectorized-function-to-repeat-blocks-of-consecutive-elements), posted by yuri kilochek on July 3, 2018; vectorized answer by Divakar, other answer by John Zwinck.
- Local file: `diffusion/structure_refinement/data_utils.py`, `repeat_blocks`.
- Local docstring states that the function is adapted from this thread. It
  adds PyTorch indexing, offsets, and other block-handling options.
- Contributions from July 2018 are subject to CC BY-SA 4.0 under [Stack Overflow's licensing policy](https://stackoverflow.com/help/licensing). [Legal code](https://creativecommons.org/licenses/by-sa/4.0/legalcode).
- Identify the exact borrowed expression and answer revision. If the function
  contains copyrightable adapted expression covered by CC BY-SA 4.0, retain
  attribution and license the adaptation under the required ShareAlike terms;
  do not subject that expression to the root noncommercial license. If that
  creates an incompatibility with other code, obtain separate permission or
  independently reimplement the function before release. A citation alone
  does not resolve that issue.

## External dependencies and data

Other separately installed dependencies and downloaded model weights remain
subject to their own licenses. These notices do not authorize redistribution
of MP-20 or other datasets, trained weights, or pretrained language models.
Record each asset's source, version, applicable terms and redistribution
permission before distributing it.

No upstream author or institution is represented as endorsing ScafVPA.
