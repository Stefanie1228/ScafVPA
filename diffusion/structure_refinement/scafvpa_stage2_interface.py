# -*- coding: utf-8 -*-
"""ScafVPA Stage2 interface helpers.

代码：scafvpa_stage2_interface.py，功能：把 Decompiler 恢复出的 pymatgen Structure
转换为 CrysLLMGen Stage2 Diffusion 可读取的 data_dict 和 PyG Data。
代码：scafvpa_stage2_interface.py，功能：保持 Decompiler.py 只负责 scaffold -> Structure，
Stage2 canonical、CrystalNN 构图、PyG Dataset 都集中在本文件。
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np


class Stage2InterfaceError(ValueError):
    """代码：Stage2InterfaceError，功能：表示 Structure 无法进入 Stage2 接口。"""


def composition_counts(structure: Any) -> Dict[str, int]:
    """代码：composition_counts，功能：从 pymatgen Structure 统计元素组成。"""

    return dict(Counter(str(site.specie.symbol) for site in structure))


def canonicalize_for_stage2(
    structure: Any,
    *,
    niggli: bool = True,
    primitive: bool = False,
) -> Tuple[Any, Dict[str, Any]]:
    """代码：canonicalize_for_stage2，功能：复现 CrysLLMGen build_crystal 的 canonical route。

    代码：canonicalize_for_stage2，功能：输入 Decompiler 的 Structure，输出 Niggli/primitive
    处理后的 Structure 和 natom/composition 是否保持不变的检查字典。
    """

    from pymatgen.core import Lattice, Structure

    before_natom = int(len(structure))
    before_comp = composition_counts(structure)
    crystal = structure
    if primitive:
        crystal = crystal.get_primitive_structure()
    if niggli:
        crystal = crystal.get_reduced_structure()
    canonical = Structure(
        lattice=Lattice.from_parameters(*crystal.lattice.parameters),
        species=crystal.species,
        coords=crystal.frac_coords,
        coords_are_cartesian=False,
    )
    after_natom = int(len(canonical))
    after_comp = composition_counts(canonical)
    checks = {
        "canonical_natom_unchanged": after_natom == before_natom,
        "canonical_composition_unchanged": after_comp == before_comp,
        "before_natom": before_natom,
        "after_natom": after_natom,
        "before_composition": before_comp,
        "after_composition": after_comp,
        "niggli": bool(niggli),
        "primitive": bool(primitive),
    }
    return canonical, checks


def _build_crystal_graph_arrays(structure: Any, graph_method: str = "crystalnn") -> Tuple[np.ndarray, np.ndarray]:
    """代码：_build_crystal_graph_arrays，功能：生成 Stage2 需要的 edge_indices/to_jimages。"""

    if graph_method == "none":
        return np.empty((0, 2), dtype=np.int64), np.empty((0, 3), dtype=np.int64)
    if graph_method != "crystalnn":
        raise Stage2InterfaceError(f"Unsupported graph_method: {graph_method}")

    from pymatgen.analysis import local_env
    from pymatgen.analysis.graphs import StructureGraph

    graph_builder = getattr(StructureGraph, "from_local_env_strategy", None)
    if graph_builder is None:
        graph_builder = StructureGraph.with_local_env_strategy
    crystal_nn = local_env.CrystalNN(distance_cutoffs=None, x_diff_weight=-1, porous_adjustment=False)
    try:
        crystal_graph = graph_builder(structure, crystal_nn)
    except Exception:
        crystal_nn = local_env.CrystalNN(
            distance_cutoffs=None,
            x_diff_weight=-1,
            porous_adjustment=False,
            search_cutoff=10,
        )
        crystal_graph = graph_builder(structure, crystal_nn)

    edge_indices: List[List[int]] = []
    to_jimages: List[List[int]] = []
    for i, j, to_jimage in crystal_graph.graph.edges(data="to_jimage"):
        image = [int(x) for x in to_jimage]
        edge_indices.append([int(j), int(i)])
        to_jimages.append(image)
        edge_indices.append([int(i), int(j)])
        to_jimages.append([-x for x in image])
    return np.asarray(edge_indices, dtype=np.int64).reshape(-1, 2), np.asarray(to_jimages, dtype=np.int64).reshape(-1, 3)


def check_stage2_domains(
    structure: Any,
    *,
    min_atomic_number: int = 1,
    max_atomic_number_exclusive: int = 100,
    min_natoms: int = 1,
    max_natoms: Optional[int] = None,
) -> Dict[str, Any]:
    """代码：check_stage2_domains，功能：检查 canonical 后结构是否落入 Stage2 支持域。"""

    atomic_numbers = [int(z) for z in structure.atomic_numbers]
    n_atom = int(len(structure))
    atomic_ok = all(min_atomic_number <= z < max_atomic_number_exclusive for z in atomic_numbers)
    natom_ok = n_atom >= min_natoms and (max_natoms is None or n_atom <= max_natoms)
    return {
        "stage2_atomic_number_ok": atomic_ok,
        "stage2_natom_ok": natom_ok,
        "atomic_numbers": atomic_numbers,
        "n_atom": n_atom,
        "min_atomic_number": int(min_atomic_number),
        "max_atomic_number_exclusive": int(max_atomic_number_exclusive),
        "min_natoms": int(min_natoms),
        "max_natoms": None if max_natoms is None else int(max_natoms),
    }


def structure_to_stage2_data_dict(
    structure: Any,
    graph_method: str = "crystalnn",
    *,
    sample_index: Optional[int] = None,
) -> Dict[str, Any]:
    """代码：structure_to_stage2_data_dict，功能：Structure -> Stage2 data_dict。

    代码：structure_to_stage2_data_dict，功能：字段名对齐 CrysLLMGen：n_atom、x_coord、
    a_type、length、angle、edge_indices、to_jimages；数组类型对齐后续 Dataset。
    """

    lattice_parameters = list(structure.lattice.parameters)
    lengths = np.asarray(lattice_parameters[:3], dtype=np.float32).reshape(1, 3)
    angles = np.asarray(lattice_parameters[3:], dtype=np.float32).reshape(1, 3)
    frac_coords = np.asarray(structure.frac_coords, dtype=np.float32).reshape(len(structure), 3)
    atom_types = np.asarray(structure.atomic_numbers, dtype=np.int64).reshape(-1)
    edge_indices, to_jimages = _build_crystal_graph_arrays(structure, graph_method=graph_method)
    data = {
        "n_atom": int(len(structure)),
        "num_nodes": int(len(structure)),
        "num_bonds": int(edge_indices.shape[0]),
        "x_coord": frac_coords,
        "a_type": atom_types,
        "length": lengths,
        "angle": angles,
        "edge_indices": edge_indices,
        "to_jimages": to_jimages,
    }
    if sample_index is not None:
        data["sample_index"] = int(sample_index)
    return data


def decompile_scaffold_text_to_stage2_data_dict(
    scaffold_text: str,
    bin_config: Dict[str, Any],
    graph_method: str = "crystalnn",
    *,
    sample_index: Optional[int] = None,
) -> Dict[str, Any]:
    """代码：decompile_scaffold_text_to_stage2_data_dict，功能：scaffold 文本直接转 Stage2 data_dict。"""

    from shared.scaffold_decompiler.Decompiler import decompile_scaffold_text_to_structure

    result = decompile_scaffold_text_to_structure(scaffold_text, bin_config)
    canonical, canonical_checks = canonicalize_for_stage2(result["structure"], niggli=True, primitive=False)
    data_dict = structure_to_stage2_data_dict(canonical, graph_method=graph_method, sample_index=sample_index)
    return {
        "structure_result": result,
        "canonical_structure": canonical,
        "canonical_checks": canonical_checks,
        "stage2_data_dict": data_dict,
    }


def jsonable(value: Any) -> Any:
    """代码：jsonable，功能：把 numpy/torch 对象转换为 JSON 可保存的 Python 类型。"""

    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    try:
        import torch

        if isinstance(value, torch.Tensor):
            return value.detach().cpu().tolist()
    except ModuleNotFoundError:
        pass
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


class ScafVPASampleDataset:
    """代码：ScafVPASampleDataset，功能：Stage2 data_dict list -> PyG Data。"""

    def __init__(self, structures: Iterable[Dict[str, Any]]):
        self.structures = list(structures)

    def __len__(self) -> int:
        return len(self.structures)

    def __getitem__(self, index: int) -> Any:
        """代码：__getitem__，功能：把单条 data_dict 统一转换为 torch_geometric.data.Data。"""

        import torch
        from torch_geometric.data import Data

        data_dict = self.structures[index]
        n_atom = int(data_dict["n_atom"])
        edge_indices = np.asarray(data_dict["edge_indices"], dtype=np.int64).reshape(-1, 2)
        to_jimages = np.asarray(data_dict["to_jimages"], dtype=np.int64).reshape(-1, 3)
        sample_index = int(data_dict.get("sample_index", index))
        num_nodes = int(data_dict.get("num_nodes", n_atom))
        num_bonds = int(data_dict.get("num_bonds", edge_indices.shape[0]))
        return Data(
            num_atoms=torch.LongTensor([n_atom]),
            num_nodes=num_nodes,
            num_bonds=num_bonds,
            lengths=torch.tensor(data_dict["length"], dtype=torch.float32).view(1, 3),
            angles=torch.tensor(data_dict["angle"], dtype=torch.float32).view(1, 3),
            frac_coords=torch.tensor(data_dict["x_coord"], dtype=torch.float32),
            atom_types=torch.tensor(data_dict["a_type"], dtype=torch.long),
            edge_index=torch.tensor(edge_indices.T, dtype=torch.long).contiguous(),
            to_jimages=torch.tensor(to_jimages, dtype=torch.long),
            sample_index=torch.tensor([sample_index], dtype=torch.long),
        )
