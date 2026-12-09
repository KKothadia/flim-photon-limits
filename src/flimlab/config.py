"""Configuration loader for flimlab.

All time parameters are in nanoseconds (ns).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import yaml


@dataclass(frozen=True)
class Config:
    """Immutable simulation and experiment configuration.

    Attributes:
        master_seed: Master integer seed for numpy.random.SeedSequence.
        T: TCSPC acquisition window length in ns.
        K: Number of time bins across [0, T].
        sigma_irf: Gaussian IRF standard deviation in ns.
        t0: Gaussian IRF center / offset in ns.
        tau_free: Free-state biosensor lifetime in ns.
        tau_bound_list: Illustrative bound-state lifetimes in ns.
        rho: Background-to-signal photon ratio N_bg / N_sig.
        n_sig_grid: Grid of expected detected signal photon counts.
        repeats_default: Default Monte Carlo repeats per condition.
        repeats_low_n: Monte Carlo repeats when N_sig <= 100.
        repeats_profile: Monte Carlo repeats for profile-likelihood coverage.
    """

    master_seed: int
    T: float
    K: int
    sigma_irf: float
    t0: float
    tau_free: float
    tau_bound_list: Tuple[float, ...]
    rho: float
    n_sig_grid: Tuple[int, ...]
    repeats_default: int
    repeats_low_n: int
    repeats_profile: int


def default_config_path() -> Path:
    """Return the path to configs/default.yaml relative to the repository root."""
    return Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> Config:
    """Load configuration from a YAML file into a frozen Config dataclass.

    Args:
        path: Path to YAML config file. If None, loads configs/default.yaml.

    Returns:
        Frozen Config instance.
    """
    cfg_path = Path(path) if path is not None else default_config_path()
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    return Config(
        master_seed=int(raw["master_seed"]),
        T=float(raw["T"]),
        K=int(raw["K"]),
        sigma_irf=float(raw["sigma_irf"]),
        t0=float(raw["t0"]),
        tau_free=float(raw["tau_free"]),
        tau_bound_list=tuple(float(v) for v in raw["tau_bound_list"]),
        rho=float(raw["rho"]),
        n_sig_grid=tuple(int(v) for v in raw["n_sig_grid"]),
        repeats_default=int(raw["repeats_default"]),
        repeats_low_n=int(raw["repeats_low_n"]),
        repeats_profile=int(raw["repeats_profile"]),
    )
