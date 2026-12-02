"""Benchmark 4: nominal-emittance beam through the cooling cell with absorbers.

Table 5 of the cooling code benchmarking note.
"""

import cooling_common as cc
import equinox as eqx
import hepunits as u
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from beamline.jax.absorber.material import MATERIALS
from beamline.jax.absorber.volume import (
    AbsorberCylinder,
    StackedMaterialVolume,
    TransformMaterialVolume,
)
from beamline.jax.coordinates import Transform
from beamline.jax.geometry import BeamPipe
from beamline.jax.integrate.stochastic import stochastic_solve
from beamline.jax.kinematics import MuonStateDz

N_BEAM = 10_000
N_Z = 201
SEED = 20240703


@pytest.mark.extended
def test_benchmark_4_cooling_cell_absorber(artifacts_dir):
    """Two LiH absorbers of half the Table 5 thickness, one at each end, so the
    beam crosses one full absorber length per cell.

    Predicted for 10 mm of the PDG LiH entry (rho = 0.82) at 200 MeV/c:
      dE = 1.7145 MeV, X0 = 970.9 mm, x/X0 = 0.0103
      transverse: cooling -0.970%, heating +0.247%, net -0.72%
      longitudinal: sigma_E 11.680 -> 11.688 MeV (+0.065%)
      RF: transit-time factor 0.652, gain 3.687 MeV, net +1.97 MeV per cell
    """
    field = cc.cooling_cell_field()
    lih = MATERIALS["lithium_hydride_LiH"]

    # An absorber at each end, as one vmapped volume
    def place(zc):
        return TransformMaterialVolume(
            transform=Transform.make_translation(z=zc),
            material=AbsorberCylinder(
                material=lih, radius=cc.APERTURE, length=cc.ABSORBER_HALF
            ),
        )

    absorbers = StackedMaterialVolume(
        volumes=eqx.filter_vmap(place)(
            jnp.array([cc.ABSORBER_HALF / 2, cc.CELL_LENGTH - cc.ABSORBER_HALF / 2])
        )
    )

    beam = cc.make_beam(
        jr.key(SEED),
        N_BEAM,
        momentum=cc.REF_MOMENTUM,
        beta_perp=107.0 * u.mm,
        eps_perp=2.5 * u.mm,
        sigma_t=0.1117 * u.ns,
        sigma_E=11.68 * u.MeV,
    )
    zs = jnp.linspace(0.0 * u.mm, cc.CELL_LENGTH, N_Z)
    keys = jr.split(jr.key(SEED + 1), N_BEAM)

    @jax.jit
    @jax.vmap
    def run(start: MuonStateDz, key) -> MuonStateDz:
        ys, _ = stochastic_solve(
            field,
            absorbers,
            start,
            zs,
            key,
            kick=cc.KICK,
            aperture=BeamPipe(radius=cc.APERTURE),
        )
        return ys

    track = run(beam, keys)

    # Aperture losses (checked every step) and muons that ranged out in an
    # absorber are no longer ALIVE; lost muons are frozen where they were lost.
    survived = np.asarray(track.is_alive()[:, -1])
    transmission = float(survived.mean())

    metadata = {
        "benchmark": "4, Table 5 (nominal emittance), 5 mm LiH at each end",
        "material": lih.name,
        "density_g_cm3": f"{lih.density / (u.g / u.cm3):.5f}",
        "note": "density is the PDG 0.82 g/cm3; benchmark Table 1 specifies 0.69",
        "absorber_half_thickness_mm": cc.ABSORBER_HALF / u.mm,
        "n_particles": N_BEAM,
        "transmission": f"{transmission:.6f}",
        "rf_phase_deg": cc.RF_PHASE_DEG,
    }
    moments = cc.write_cell_artifacts(
        artifacts_dir, "benchmark_4_cell_absorber", zs, track, survived, metadata
    )

    # Table 5 sigma_x is 11.9 mm, so the aperture is only 6.9 sigma away and
    # some loss is expected; anything drastic means the optics are wrong.
    assert transmission > 0.5, f"transmission {transmission:.3f} implausibly low"
    assert moments["eps_t"][-1] < moments["eps_t"][0], (
        "transverse emittance did not cool; check absorber placement and RF phase sign"
    )