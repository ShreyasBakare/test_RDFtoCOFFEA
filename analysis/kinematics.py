"""
Kinematic helpers operating on awkward-array records from EDM4hep.

FCCSchema_edm4hep1 renames momentum components to px/py/pz for all collections.
ReconstructedParticleData fields: px, py, pz, energy, mass, charge
MCParticleData fields:             px, py, pz, mass, PDG, generatorStatus
"""

import numpy as np
import awkward as ak


def p_mag(particles):
    return np.sqrt(particles.px**2 + particles.py**2 + particles.pz**2)


def pt(particles):
    return np.sqrt(particles.px**2 + particles.py**2)


def eta(particles):
    p_t = pt(particles)
    p_t_safe = ak.where(p_t > 0, p_t, 1e-10)
    theta = np.arctan2(p_t_safe, particles.pz)
    return -np.log(np.tan(theta / 2.0))


def phi(particles):
    return np.arctan2(particles.py, particles.px)


def cos_theta(particles):
    pmag = p_mag(particles)
    pmag_safe = ak.where(pmag > 0, pmag, 1e-10)
    return particles.pz / pmag_safe


def energy_mc(mc_particles):
    """MCParticleData has no energy field — compute from p and m."""
    p2 = mc_particles.px**2 + mc_particles.py**2 + mc_particles.pz**2
    return np.sqrt(p2 + mc_particles.mass**2)


def delta_phi(phi1, phi2):
    dphi = phi1 - phi2
    return dphi - (2.0 * np.pi) * np.round(dphi / (2.0 * np.pi))


def delta_r(eta1, phi1, eta2, phi2):
    return np.sqrt((eta1 - eta2)**2 + delta_phi(phi1, phi2)**2)


def invariant_mass(px, py, pz, e):
    return np.sqrt(np.maximum(0.0, e**2 - px**2 - py**2 - pz**2))
