"""CSV tables with '# key=value' metadata lines"""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import numpy.typing as npt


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
