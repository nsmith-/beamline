"""CSV tables with '# key=value' metadata lines"""

from collections.abc import Mapping, Sequence
from pathlib import Path

import hepunits as u
import numpy as np
import numpy.typing as npt

from beamline.jax.kinematics import ParticleState


def write_table_csv(
    path: Path,
    columns: Mapping[str, npt.ArrayLike],
    *,
    metadata: Mapping[str, object] | None = None,
    fmt: str = "%.10g",
) -> None:
    """Write equal-length columns to CSV, preceded by '# key=value' lines"""
    names = list(columns)
    data = np.column_stack([np.asarray(columns[n]) for n in names])
    with open(path, "w") as f:
        f.writelines(f"# {k}={v}\n" for k, v in (metadata or {}).items())
        f.write(",".join(names) + "\n")
        np.savetxt(f, data, delimiter=",", fmt=fmt)


def read_table_csv(path: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Inverse of ``write_table_csv``: (columns, metadata)"""
    metadata = {}
    with open(path) as f:
        line = f.readline()
        while line.startswith("#"):
            key, _, value = line[1:].strip().partition("=")
            metadata[key] = value
            line = f.readline()
        names = line.strip().split(",")
        data = np.loadtxt(f, delimiter=",", ndmin=2)
    return {n: data[:, i] for i, n in enumerate(names)}, metadata


def write_states_csv(
    path: Path,
    states: ParticleState,
    *,
    index_names: Sequence[str] = (),
    metadata: Mapping[str, object] | None = None,
) -> None:
    """Write a batch of particle states to CSV, one row per state

    Columns are x, y, z, ct [mm] and pxc, pyc, pzc, E [MeV].

    Args:
        path: Output file
        states: A ParticleState, with any number of leading batch dimensions
        index_names: If given, one name per batch dimension; the index along each
            is written as a leading integer column
        metadata: Passed to ``write_table_csv``
    """
    pos, mom = states.kin.p, states.kin.t
    batch_shape = pos.x.shape
    if index_names and len(index_names) != len(batch_shape):
        msg = f"Expected {len(batch_shape)} index names, got {len(index_names)}"
        raise ValueError(msg)
    columns: dict[str, npt.ArrayLike] = {}
    if index_names:
        columns.update(zip(index_names, np.indices(batch_shape), strict=True))
    columns |= {
        "x": pos.x / u.mm,
        "y": pos.y / u.mm,
        "z": pos.z / u.mm,
        "ct": pos.ct / u.mm,
        "pxc": mom.x / u.MeV,
        "pyc": mom.y / u.MeV,
        "pzc": mom.z / u.MeV,
        "E": mom.ct / u.MeV,
    }
    write_table_csv(
        path, {k: np.ravel(v) for k, v in columns.items()}, metadata=metadata
    )
