import jax
import jax.numpy as jnp
import numpy as np
import pytest

from beamline.jax.coordinates import Cartesian3, Tangent
from beamline.jax.geometry import (
    CylinderVolume,
    line_cylinder_intersection,
    line_plane_intersection,
)
from beamline.jax.types import SFloat


def approx(val):
    return pytest.approx(val, rel=1e-15, abs=1e-15)


def test_line_plane_intersection():
    pcenter = Cartesian3.make()
    pu = Cartesian3.make(x=1.0)
    pv = Cartesian3.make(y=1.0)

    ray = Tangent(
        p=Cartesian3.make(z=-1.0),
        t=Cartesian3.make(z=1.0),
    )
    t, u, v = line_plane_intersection(ray, pcenter, pu, pv)
    assert t == approx(1.0)
    assert u == approx(0.0)
    assert v == approx(0.0)

    ray = Tangent(
        p=Cartesian3.make(z=-1.0),
        t=Cartesian3.make(x=1.0, z=1.0),
    )
    t, u, v = line_plane_intersection(ray, pcenter, pu, pv)
    assert t == approx(1.0)
    assert u == approx(1.0)
    assert v == approx(0.0)

    ray = Tangent(
        p=Cartesian3.make(z=-1.0),
        t=Cartesian3.make(x=1.0),
    )
    t, u, v = line_plane_intersection(ray, pcenter, pu, pv)
    assert jnp.isnan(t)
    assert u == jnp.inf
    assert v == -jnp.inf  # must be an artifact of the algorithm


def test_line_plane_intersection_grad():
    def ray_plane(plane_z):
        pcenter = Cartesian3.make(z=plane_z)
        pu = Cartesian3.make(x=1.0, z=plane_z)
        pv = Cartesian3.make(y=1.0, z=plane_z)
        ray = Tangent(
            p=Cartesian3.make(z=-1.0),
            t=Cartesian3.make(x=1.0, z=1.0),
        )
        t, u, v = line_plane_intersection(ray, pcenter, pu, pv)
        return t, u, v

    t, u, v = ray_plane(0.0)
    assert t == approx(1.0)
    assert u == approx(1.0)
    assert v == approx(0.0)

    dt_dz, du_dz, dv_dz = jax.jacfwd(ray_plane)(0.0)
    assert dt_dz == approx(1.0)
    assert du_dz == approx(1.0)
    assert dv_dz == approx(0.0)

    dt_dz, du_dz, dv_dz = jax.jacrev(ray_plane)(0.0)
    assert dt_dz == approx(1.0)
    assert du_dz == approx(1.0)
    assert dv_dz == approx(0.0)

    # TODO: test more exotic cases


def test_line_cylinder_intersection():
    cyl_point = Cartesian3.make()
    cyl_axis = Cartesian3.make(x=1.0)

    # at boundary
    ray = Tangent(
        p=Cartesian3.make(y=-1.0),
        t=Cartesian3.make(y=1.0),
    )
    t, h = line_cylinder_intersection(ray, cyl_point, cyl_axis)
    assert t == approx(0.0)
    assert h == approx(0.0)

    # inside the cylinder
    ray = Tangent(
        p=Cartesian3.make(z=0.1),
        t=Cartesian3.make(z=1.0),
    )
    t, h = line_cylinder_intersection(ray, cyl_point, cyl_axis)
    assert t == approx(-0.9)
    assert h == approx(0.0)

    # approaching the cylinder
    ray = Tangent(
        p=Cartesian3.make(y=-2.0),
        t=Cartesian3.make(y=1.0),
    )
    t, h = line_cylinder_intersection(ray, cyl_point, cyl_axis)
    assert t == approx(1.0)
    assert h == approx(0.0)

    # inside with axial motion
    ray = Tangent(
        p=Cartesian3.make(),
        t=Cartesian3.make(x=2.0, y=2.0),
    )
    t, h = line_cylinder_intersection(ray, cyl_point, cyl_axis)
    assert t == approx(-0.5)
    assert h == approx(1.0)

    # parallel to axis
    ray = Tangent(
        p=Cartesian3.make(x=0.1, y=-1.0),
        t=Cartesian3.make(x=1.0),
    )
    t, h = line_cylinder_intersection(ray, cyl_point, cyl_axis)
    assert t == jnp.inf
    assert h == jnp.inf

    # check with a different radius
    cyl_axis = Cartesian3.make(z=3.0)
    ray = Tangent(
        p=Cartesian3.make(y=0.5, z=1.0),
        t=Cartesian3.make(y=1.0),
    )
    t, h = line_cylinder_intersection(ray, cyl_point, cyl_axis)
    assert t == approx(-2.5)
    assert h == approx(1.0)


def test_line_cylinder_intersection_grad():
    def ray_cylinder(cyl_radius):
        cyl_point = Cartesian3.make()
        cyl_axis = Cartesian3.make(x=cyl_radius)
        ray = Tangent(
            p=Cartesian3.make(y=0.25),
            t=Cartesian3.make(y=1.0),
        )
        t, h = line_cylinder_intersection(ray, cyl_point, cyl_axis)
        return t, h

    t, h = ray_cylinder(1.0)
    assert t == approx(-0.75)
    assert h == approx(0.0)

    dt_dr, dh_dr = jax.jacfwd(ray_cylinder)(1.0)
    assert dt_dr == approx(-1.0)
    assert dh_dr == approx(0.0)

    dt_dr, dh_dr = jax.jacrev(ray_cylinder)(1.0)
    assert dt_dr == approx(-1.0)
    assert dh_dr == approx(0.0)

    def ray_cylinder(cyl_x):
        cyl_point = Cartesian3.make(x=cyl_x)
        cyl_axis = Cartesian3.make(x=1.0)
        ray = Tangent(
            p=Cartesian3.make(x=-1.0),
            t=Cartesian3.make(x=1.0),
        )
        t, h = line_cylinder_intersection(ray, cyl_point, cyl_axis)
        return t, h

    t, h = ray_cylinder(0.0)
    assert t == jnp.inf
    assert h == jnp.inf

    # When parallel, gradients are zero

    dt_dx, dh_dx = jax.jacfwd(ray_cylinder)(0.0)
    assert dt_dx == 0.0
    assert dh_dx == 0.0

    dt_dx, dh_dx = jax.jacrev(ray_cylinder)(0.0)
    assert dt_dx == 0.0
    assert dh_dx == 0.0


def _ray_cylinder(v):
    """(t, h) for a unit-radius cylinder along z, ray v = [x, y, z, tx, ty, tz]"""
    ray = Tangent(
        p=Cartesian3.make(x=v[0], y=v[1], z=v[2]),
        t=Cartesian3.make(x=v[3], y=v[4], z=v[5]),
    )
    return line_cylinder_intersection(ray, Cartesian3.make(), Cartesian3.make(z=1.0))


NO_HIT_RAYS = {
    "misses": [4.0, -3.0, 0.0, 0.01, 1.0, 0.3],
    "misses_perpendicular_to_axis": [4.0, -3.0, 0.0, 0.0, 1.0, 0.0],
    "passed": [0.2, 3.0, 0.0, 0.01, 1.0, 0.3],
    "parallel_inside": [0.2, 0.0, 0.0, 0.0, 0.0, 1.0],
    "parallel_outside": [4.0, 0.0, 0.0, 0.0, 0.0, 1.0],
}


@pytest.mark.parametrize("case", NO_HIT_RAYS)
def test_line_cylinder_intersection_no_hit(case):
    """Without an intersection, (t, h) = (inf, inf) with zero (not NaN) gradient

    Regression test: a ray missing the cylinder used to return t = -inf and a
    NaN reverse-mode gradient w.r.t. the ray direction (0 * inf from the masked
    branch), which poisons any gradient taken through the step size controller.
    """
    v = jnp.array(NO_HIT_RAYS[case])
    t, h = _ray_cylinder(v)
    assert t == jnp.inf
    assert h == jnp.inf

    def finite_part(v):
        # as in BoundaryAwareStepSizeController._softclip_sdf: the infinite
        # result is masked downstream, but its derivative is still propagated
        t, h = _ray_cylinder(v)
        return jnp.where(jnp.isfinite(t), t, 0.0) + jnp.where(jnp.isfinite(h), h, 0.0)

    for jac in (jax.jacfwd, jax.jacrev):
        np.testing.assert_array_equal(jac(finite_part)(v), 0.0)
        for dout in jac(_ray_cylinder)(v):
            np.testing.assert_array_equal(dout, 0.0)


@pytest.mark.parametrize(
    "v",
    [
        [0.2, -3.0, 0.5, 0.01, 1.0, 0.3],  # approaching
        [0.2, 0.3, 0.5, 0.01, 1.0, 0.3],  # inside
        [0.2, 0.3, 0.5, 0.7, 0.0, 0.0],  # inside, perpendicular to the axis
    ],
)
def test_line_cylinder_intersection_ray_grad(v):
    """Gradients w.r.t. the ray agree between modes and with finite differences"""
    v = jnp.array(v)
    t, h = _ray_cylinder(v)
    assert jnp.isfinite(t)
    assert jnp.isfinite(h)

    def stacked(v):
        return jnp.stack(_ray_cylinder(v))

    jfwd = jax.jacfwd(stacked)(v)
    jrev = jax.jacrev(stacked)(v)
    np.testing.assert_allclose(jfwd, jrev, rtol=1e-12, atol=1e-12)
    eps = 1e-6
    fd = jnp.stack(
        [
            (stacked(v.at[i].add(eps)) - stacked(v.at[i].add(-eps))) / (2 * eps)
            for i in range(v.size)
        ],
        axis=1,
    )
    np.testing.assert_allclose(jfwd, fd, rtol=1e-7, atol=1e-7)


def test_line_cylinder_intersection_grazing():
    """A ray tangent to the cylinder touches it, with finite gradients"""
    v = jnp.array([1.0, -2.0, 0.0, 0.0, 1.0, 0.5])
    t, h = _ray_cylinder(v)
    assert t == approx(2.0)
    assert h == approx(1.0)
    for jac in (jax.jacfwd, jax.jacrev):
        for dout in jac(_ray_cylinder)(v):
            assert jnp.all(jnp.isfinite(dout))


class ConcreteCylinderVolume(CylinderVolume):
    radius: SFloat
    length: SFloat


def test_cylinder_volume():
    volume = ConcreteCylinderVolume(
        radius=1.0,
        length=2.0,
    )
    assert volume.radius == 1.0
    assert volume.length == 2.0

    # head-on, before
    ray = Tangent(
        p=Cartesian3.make(z=-2.0),
        t=Cartesian3.make(z=1.0),
    )
    assert volume.signed_time_to_boundary(ray) == approx(1.0)

    # head-on, inside
    ray = Tangent(
        p=Cartesian3.make(),
        t=Cartesian3.make(z=1.0),
    )
    assert volume.signed_time_to_boundary(ray) == approx(-1.0)

    # head-on, past
    ray = Tangent(
        p=Cartesian3.make(z=2.0),
        t=Cartesian3.make(z=1.0),
    )
    assert volume.signed_time_to_boundary(ray) == jnp.inf

    # angled, before
    ray = Tangent(
        p=Cartesian3.make(z=-2.0),
        t=Cartesian3.make(x=0.25, z=1.0),
    )
    assert volume.signed_time_to_boundary(ray) == approx(1.0)

    # angled, inside
    ray = Tangent(
        p=Cartesian3.make(x=0.5, z=0.0),
        t=Cartesian3.make(x=0.25, z=1.0),
    )
    assert volume.signed_time_to_boundary(ray) == approx(-1.0)


RADIUS = 100.0
LENGTH = 100.0


def test_cylinder_volume_exits():
    """Inside the cylinder, exits through the side wall count as well as the ends

    Regression: line_cylinder_intersection returns a negative time for a ray
    starting inside, which the search for the smallest non-negative time dropped.
    """
    volume = ConcreteCylinderVolume(radius=RADIUS, length=LENGTH)
    sideways = Tangent(p=Cartesian3.make(x=40.0), t=Cartesian3.make(x=1.0))
    assert float(volume.signed_time_to_boundary(sideways)) == pytest.approx(-60.0)
    # 45 degrees: leaves through the side (10 mm) before the end face (50 mm)
    oblique = Tangent(p=Cartesian3.make(x=90.0), t=Cartesian3.make(x=1.0, z=1.0))
    assert float(volume.signed_time_to_boundary(oblique)) == pytest.approx(-10.0)
    # Outside, missing everything: must not be reported as inside (-inf)
    outside = Tangent(
        p=Cartesian3.make(x=-150.0, z=10.0), t=Cartesian3.make(x=-1.0, z=0.1)
    )
    assert float(volume.signed_time_to_boundary(outside)) == jnp.inf


def test_cylinder_volume_random_rays():
    """Compare to the overlap of the time intervals inside the side and ends"""
    volume = ConcreteCylinderVolume(radius=RADIUS, length=LENGTH)
    n = 5000
    rng = np.random.default_rng(0)
    pos = rng.uniform(-160.0, 160.0, (n, 3))
    vec = rng.normal(size=(n, 3))

    a = np.sum(vec[:, :2] ** 2, axis=1)
    b = np.sum(pos[:, :2] * vec[:, :2], axis=1)
    disc = b**2 - a * (np.sum(pos[:, :2] ** 2, axis=1) - RADIUS**2)
    root = np.sqrt(np.maximum(disc, 0.0))
    z_times = np.sort(
        [(s * LENGTH / 2 - pos[:, 2]) / vec[:, 2] for s in (-1, 1)], axis=0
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
            lambda p, v: volume.signed_time_to_boundary(
                Tangent(p=Cartesian3(coords=p), t=Cartesian3(coords=v))
            )
        )(pos, vec)
    np.testing.assert_allclose(actual, expected, rtol=1e-8)
