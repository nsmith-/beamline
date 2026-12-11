"""Tests for batched modules"""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from beamline.jax.absorber.material import MATERIALS
from beamline.jax.absorber.volume import (
    AbsorberCylinder,
    StackedMaterialVolume,
    TransformMaterialVolume,
)
from beamline.jax.coordinates import Cartesian3, Tangent, Transform
from beamline.jax.emfield import StackedField, TransformEMField
from beamline.jax.magnet.solenoid import ThickSolenoid


def _place_absorber(z):
    return TransformMaterialVolume(
        transform=Transform.make_translation(z=z),
        material=AbsorberCylinder(
            material=MATERIALS["lithium_hydride_LiH"], radius=10.0, length=20.0
        ),
    )


def _place_coil(z):
    return TransformEMField(
        transform=Transform.make_translation(z=z),
        field=ThickSolenoid(Rin=10.0, Rout=20.0, jphi=1.0, L=20.0),
    )


@pytest.mark.parametrize(
    ("stacked", "place"),
    [
        (lambda v: StackedMaterialVolume(volumes=v), _place_absorber),
        (lambda v: StackedField(fields=v), _place_coil),
    ],
)
def test_vmapped_python_scalars_are_batched(stacked, place):
    """Python scalars that filter_vmap leaves unbatched survive stop_gradient

    Regression: stop_gradient (as in stochastic_solve's step-size control) turned
    them into rank-0 arrays, which could not be vmapped over.
    """
    zs = jnp.array([0.0, 100.0, 200.0])
    vol = stacked(eqx.filter_vmap(place)(zs))
    assert all(x.shape[0] == len(zs) for x in jax.tree.leaves(vol))
    ray = Tangent(p=Cartesian3.make(x=5.0, z=-50.0), t=Cartesian3.make(z=1.0))
    t = vol.signed_time_to_boundary(ray)
    assert jax.lax.stop_gradient(vol).signed_time_to_boundary(ray) == t
