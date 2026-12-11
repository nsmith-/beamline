"""Tests for CSV table helpers"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from beamline.jax.coordinates import Cartesian3, Cartesian4
from beamline.jax.kinematics import MuonStateDz
from beamline.jax.util.table_io import read_table_csv, write_states_csv


def test_states_csv_roundtrip(tmp_path):
    def make(x, ct):
        return MuonStateDz.make(
            position=Cartesian4.make(x=x, ct=ct),
            momentum=Cartesian3.make(y=x, z=200.0),
            q=1,
        )

    states = jax.vmap(jax.vmap(make, (None, 0)), (0, None))(
        jnp.array([1.0, 2.0, 3.0]), jnp.array([10.0, 20.0])
    )
    path = tmp_path / "states.csv"
    write_states_csv(
        path, states, index_names=("particle", "step"), metadata={"note": "hi"}
    )
    columns, metadata = read_table_csv(path)
    assert metadata == {"note": "hi"}
    assert list(columns) == (
        ["particle", "step", "x", "y", "z", "ct", "pxc", "pyc", "pzc", "E"]
    )
    np.testing.assert_array_equal(columns["particle"], [0, 0, 1, 1, 2, 2])
    np.testing.assert_array_equal(columns["step"], [0, 1, 0, 1, 0, 1])
    np.testing.assert_allclose(columns["x"], [1, 1, 2, 2, 3, 3])
    np.testing.assert_allclose(columns["ct"], [10, 20, 10, 20, 10, 20])
    np.testing.assert_allclose(columns["E"], np.ravel(states.kin.t.ct))

    with pytest.raises(ValueError, match="index names"):
        write_states_csv(path, states, index_names=("particle",))
