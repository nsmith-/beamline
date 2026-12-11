"""Tests for beam moments"""

import hepunits as u
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from beamline.jax.coordinates import Cartesian3, Cartesian4
from beamline.jax.kinematics import MuonStateDz
from beamline.jax.util.beam import beam_moments


@jax.vmap
def _state(x, y, z, px, py) -> MuonStateDz:
    return MuonStateDz.make(
        position=Cartesian4.make(x=x, y=y, z=z),
        momentum=Cartesian3.make(x=px, y=py, z=200.0 * u.MeV),
        q=1,
    )


def _beam(slope=0.0, n: int = 1000) -> MuonStateDz:
    """A beam on the plane z = 500 mm + slope * x"""
    x, y, px, py = 10.0 * jr.normal(jr.key(0), (4, n))
    return _state(x, y, 500.0 * u.mm + slope * x, px, py)


@pytest.mark.parametrize("slope", [0.0, 0.3])
def test_plane_fit(slope):
    """A (possibly tilted) planar beam has zero residual, and the right normal"""
    m = beam_moments(_beam(slope))
    assert float(m["plane_residual_max"]) < 1e-9
    normal = np.array([-slope, 0.0, 1.0]) / np.hypot(slope, 1.0)
    np.testing.assert_allclose(m["plane_normal"], normal, atol=1e-9)


def test_plane_residual_masked():
    """One stray particle shows up in the residuals unless masked out"""
    beam = _beam()
    x, y, z = (beam.kin.p.x, beam.kin.p.y, beam.kin.p.z.at[3].add(20.0))
    beam = _state(x, y, z, beam.kin.t.x, beam.kin.t.y)
    n = x.shape[0]
    stray = beam_moments(beam)
    assert float(stray["plane_residual_max"]) == pytest.approx(20.0, rel=0.05)
    masked = beam_moments(beam, jnp.arange(n) != 3)
    assert float(masked["plane_residual_max"]) < 1e-9


def test_gradient_finite():
    """The plane fit does not spoil gradients, even for an exactly planar beam"""
    beam = _beam()
    eps = jax.jit(
        lambda s: beam_moments(
            _state(
                s * beam.kin.p.x,
                beam.kin.p.y,
                beam.kin.p.z,
                beam.kin.t.x,
                beam.kin.t.y,
            )
        )["eps_t"]
    )
    # only x is scaled, so eps_t ~ s^(1/2)
    assert float(jax.grad(eps)(1.0)) == pytest.approx(float(eps(1.0)) / 2)
    assert float(jax.jacfwd(eps)(1.0)) == pytest.approx(float(eps(1.0)) / 2)


def test_needs_one_batch_axis():
    beam = _beam()
    with pytest.raises(ValueError, match="one batch axis"):
        beam_moments(jax.tree.map(lambda a: a[0], beam))
    with pytest.raises(ValueError, match="one batch axis"):
        beam_moments(jax.tree.map(lambda a: a[None], beam))
