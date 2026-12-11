"""Tests for the material volume geometry (``AbsorberCylinder``)."""

import hepunits as u
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from beamline.jax.absorber.material import MATERIALS
from beamline.jax.absorber.volume import AbsorberCylinder
from beamline.jax.coordinates import Cartesian3, Tangent

ABSORBER_RADIUS = 100.0 * u.mm
ABSORBER_LENGTH = 100.0 * u.mm


def make_absorber(char_length: float = 10.0 * u.mm) -> AbsorberCylinder:
    return AbsorberCylinder(
        material=MATERIALS["lithium_hydride_LiH"],
        radius=ABSORBER_RADIUS,
        length=ABSORBER_LENGTH,
        char_length=char_length,
    )


def test_absorber_geometry():
    """contains/signed_time_to_boundary match the expected cylindrical bounds."""
    absorber = make_absorber()

    assert bool(absorber.contains(Cartesian3.make()))  # origin, inside
    assert not bool(absorber.contains(Cartesian3.make(z=100.0 * u.mm)))  # past end
    assert not bool(absorber.contains(Cartesian3.make(x=150.0 * u.mm)))  # past radius

    # On-axis ray approaching the front face (at z = -length/2 = -50 mm) from
    # z = -200 mm at unit speed: outside, nearest surface 150 mm ahead → positive.
    entering = Tangent(p=Cartesian3.make(z=-200.0 * u.mm), t=Cartesian3.make(z=1.0))
    assert float(absorber.signed_time_to_boundary(entering)) == pytest.approx(
        150.0 * u.mm, rel=1e-6
    )

    # A ray offset beyond the radius, parallel to the axis, never enters → inf.
    missing = Tangent(
        p=Cartesian3.make(x=150.0 * u.mm, z=-200.0 * u.mm), t=Cartesian3.make(z=1.0)
    )
    assert jnp.isinf(absorber.signed_time_to_boundary(missing))


def test_signed_time_to_boundary_exact_exits():
    """Inside the cylinder, exits through the side wall count as well as the ends

    Regression: line_cylinder_intersection returns a negative time for a ray
    starting inside, which the search for the smallest non-negative time dropped.
    """
    absorber = make_absorber()
    sideways = Tangent(p=Cartesian3.make(x=40.0), t=Cartesian3.make(x=1.0))
    assert float(absorber.signed_time_to_boundary(sideways)) == pytest.approx(-60.0)
    # 45 degrees: leaves through the side (10 mm) before the end face (50 mm)
    oblique = Tangent(p=Cartesian3.make(x=90.0), t=Cartesian3.make(x=1.0, z=1.0))
    assert float(absorber.signed_time_to_boundary(oblique)) == pytest.approx(-10.0)
    # Outside, missing everything: must not be reported as inside (-inf)
    outside = Tangent(
        p=Cartesian3.make(x=-150.0, z=10.0), t=Cartesian3.make(x=-1.0, z=0.1)
    )
    assert float(absorber.signed_time_to_boundary(outside)) == jnp.inf


def test_signed_time_to_boundary_random_rays():
    """Compare to the overlap of the time intervals inside the side and ends"""
    absorber = make_absorber()
    n = 5000
    rng = np.random.default_rng(0)
    pos = rng.uniform(-160.0, 160.0, (n, 3))
    vec = rng.normal(size=(n, 3))

    a = np.sum(vec[:, :2] ** 2, axis=1)
    b = np.sum(pos[:, :2] * vec[:, :2], axis=1)
    disc = b**2 - a * (np.sum(pos[:, :2] ** 2, axis=1) - ABSORBER_RADIUS**2)
    root = np.sqrt(np.maximum(disc, 0.0))
    z_times = np.sort(
        [(s * ABSORBER_LENGTH / 2 - pos[:, 2]) / vec[:, 2] for s in (-1, 1)], axis=0
    )
    enter = np.maximum((-b - root) / a, z_times[0])
    leave = np.minimum((-b + root) / a, z_times[1])
    hit = (disc > 0.0) & (enter < leave) & (leave > 0.0)
    inside = hit & (enter < 0.0)
    assert 0 < np.sum(inside) < np.sum(hit)  # all cases are sampled
    expected = np.where(inside, -leave, np.where(hit, enter, np.inf))

    # line_cylinder_intersection computes a (masked) NaN for rays that miss the
    # infinite cylinder entirely
    with jax.debug_nans(False):
        actual = jax.vmap(
            lambda p, v: absorber.signed_time_to_boundary(
                Tangent(p=Cartesian3(coords=p), t=Cartesian3(coords=v))
            )
        )(pos, vec)
    np.testing.assert_allclose(actual, expected, rtol=1e-8)
