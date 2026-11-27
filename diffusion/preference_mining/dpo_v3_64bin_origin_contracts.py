"""Independent 64-bin Origin-only RTMP_V3 contract.

The historical three-group V3 contract remains in ``dpo_v3_contracts.py``.
This module intentionally owns only the 64-bin Origin D7 experiment and never
uses a 32-bin writable directory.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from shared.runtime_support.dpo_candidate_io import stable_json_sha256
from shared.rtmp_preference_mining.dpo_v3_contracts import PAIR_CONFIG_V3, PAIR_CONFIG_V3_SHA256, RECALL_CONFIG_V3
from shared.runtime_support.scafvpa_64bin_contract import DIFFUSION_STEPS, MATERIALIZATION_ROOT


V3_64BIN_ORIGIN_EXPERIMENTS = ("origin_D7",)
V3_64BIN_ORIGIN_EXPERIMENT = V3_64BIN_ORIGIN_EXPERIMENTS[0]
EXPECTED_ROLLOUT_SIZE_64BIN_ORIGIN = 10_000
DIFFUSION_STEPS_64BIN_ORIGIN = DIFFUSION_STEPS
FROZEN_RECALL_MODE_64BIN_ORIGIN = "L4b"
GOLDEN_DIRECTORY_64BIN_ORIGIN = "golden_v3_64bin_origin_r1"
MATERIALIZED_SOURCE_ROOT_64BIN_ORIGIN = MATERIALIZATION_ROOT / "metrics"


@dataclass(frozen=True)
class V364BinOriginPaths:
    root: Path = Path(os.environ.get(
        "SCAFVPA_64BIN_DPO_ROOT",
        "/yourpath",
    ))

    @property
    def source(self) -> Path:
        return self.root / "source"

    @property
    def metrics(self) -> Path:
        return self.root / "metrics"

    @property
    def preference(self) -> Path:
        return self.root / "preference"

    @property
    def contracts(self) -> Path:
        return self.root / "contracts"

    @property
    def golden(self) -> Path:
        return self.root / GOLDEN_DIRECTORY_64BIN_ORIGIN

    @property
    def logs(self) -> Path:
        return self.root / "logs"


V3_64BIN_ORIGIN_PATHS = V364BinOriginPaths()

# Numeric/matching rules remain byte-for-byte bound to the historical V3
# contract.  The only scope change is that the review contract has one group.
PAIR_CONFIG_64BIN_ORIGIN_SHA256 = PAIR_CONFIG_V3_SHA256
RECALL_CONFIG_64BIN_ORIGIN = {
    **RECALL_CONFIG_V3,
    "scope": "64bin_origin_only",
    "three_group_shared_mode_required": False,
    "frozen_mode": FROZEN_RECALL_MODE_64BIN_ORIGIN,
    "automatic_mode_switch_forbidden": True,
}
RECALL_CONFIG_64BIN_ORIGIN_SHA256 = stable_json_sha256(RECALL_CONFIG_64BIN_ORIGIN)


def source_paths_64bin_origin() -> dict[str, Path]:
    root = MATERIALIZED_SOURCE_ROOT_64BIN_ORIGIN
    return {
        "lineage_audit": root / "lineage_hash_audit_64bin.json",
        "raw_metrics": root / "raw_metrics_v2.jsonl",
        "prescaler_metrics": root / "candidate_metrics_prescaler_64bin.jsonl",
        "projection": root / "candidate_projection_64bin.jsonl",
        "leakage_clusters": root / "leakage_s2_clusters.jsonl",
        "leakage_manifest": root / "leakage_cluster_manifest.json",
    }
