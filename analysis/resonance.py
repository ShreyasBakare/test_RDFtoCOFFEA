"""
Z -> ll candidate builder and H -> llgamma candidate builder.

Physics exactly matches ZHfunctions::resonanceBuilder_mass_recoil:
    - OS same-flavour lepton pair
    - both legs must have p > p_lep_min (default 17 GeV)
    - best pair minimises: (1-f)*(m_ll - m_Z)^2 + f*(m_recoil - m_H)^2
"""

import numpy as np
import awkward as ak
from analysis import kinematics as kin


M_Z = 91.1876   # GeV
M_H = 125.09    # GeV
ECM = 240.0     # GeV


def _pair_mass_and_recoil(l1, l2, px_l1, py_l1, pz_l1, e_l1,
                                   px_l2, py_l2, pz_l2, e_l2, ecm):
    px = px_l1 + px_l2
    py = py_l1 + py_l2
    pz = pz_l1 + pz_l2
    e = e_l1 + e_l2
    m_ll = kin.invariant_mass(px, py, pz, e)
    m_recoil = kin.invariant_mass(-px, -py, -pz, ecm - e)
    return m_ll, m_recoil, px, py, pz, e


def build_z_candidate(leptons, lep_px, lep_py, lep_pz, lep_e,
                       ecm=ECM, m_z=M_Z, m_h=M_H,
                       chi2_frac=0.0, p_lep_min=17.0):
    """
    Find the OS SF lepton pair that best reconstructs the Z.

    Parameters
    ----------
    leptons        : awkward array of ReconstructedParticleData [event][n_lep]
    lep_px/py/pz/e : 4-momentum to use for each lepton [event][n_lep]
                     pass reco kinematics directly, or MC-matched from mc_tools
    chi2_frac      : weight of the recoil term (0 = Z-mass only, 1 = recoil only)
    p_lep_min      : minimum momentum [GeV] required for both Z-candidate legs

    Returns
    -------
    z_p4           : dict with keys px, py, pz, energy, mass for the Z candidate
    z_lep1, z_lep2 : the two leptons chosen for the Z
    has_z          : bool per event (False if no valid OS SF pair passes the p cut)
    """
    # All 2-combinations of leptons within each event
    pairs    = ak.combinations(leptons, 2, axis=1, fields=["l1", "l2"])
    pair_idx = ak.argcombinations(leptons, 2, axis=1, fields=["l1", "l2"])

    # 4-momenta for each combination — combine lepton 4-vecs in the same pairing order
    p4 = ak.combinations(
        ak.zip({"px": lep_px, "py": lep_py, "pz": lep_pz, "e": lep_e}),
        2, axis=1, fields=["l1", "l2"]
    )

    l1 = pairs["l1"]
    l2 = pairs["l2"]
    p1 = p4["l1"]
    p2 = p4["l2"]

    # Opposite sign
    os = l1.charge * l2.charge < 0

    # Same flavour: muon mass ≈ 0.1057 GeV, electron mass ≈ 0.000511 GeV
    sf = np.abs(np.abs(l1.mass) - np.abs(l2.mass)) < 1e-3

    # Momentum floor on both legs (using RECO momentum, not MC, for the cut)
    p_mag_1 = kin.p_mag(l1)
    p_mag_2 = kin.p_mag(l2)
    p_ok = (p_mag_1 > p_lep_min) & (p_mag_2 > p_lep_min)

    valid = os & sf & p_ok

    px = p1.px + p2.px
    py = p1.py + p2.py
    pz = p1.pz + p2.pz
    e  = p1.e  + p2.e

    m_ll = kin.invariant_mass(px, py, pz, e)
    m_recoil = kin.invariant_mass(-px, -py, -pz, ecm - e)

    chi2 = (1.0 - chi2_frac) * (m_ll - m_z)**2 + chi2_frac * (m_recoil - m_h)**2

    # Mask invalid pairs with infinity so argmin ignores them
    chi2_masked = ak.where(valid, chi2, np.inf)

    has_z = ak.any(valid, axis=1)
    best = ak.argmin(chi2_masked, axis=1, keepdims=True)

    # Extract best pair — objects and original indices
    best_l1   = ak.firsts(l1[best])
    best_l2   = ak.firsts(l2[best])
    best_p1   = ak.firsts(p4["l1"][best])
    best_p2   = ak.firsts(p4["l2"][best])
    best_idx1 = ak.firsts(pair_idx["l1"][best])   # index in original leptons array
    best_idx2 = ak.firsts(pair_idx["l2"][best])

    z_px = best_p1.px + best_p2.px
    z_py = best_p1.py + best_p2.py
    z_pz = best_p1.pz + best_p2.pz
    z_e  = best_p1.e  + best_p2.e

    z_p4 = {
        "px": z_px, "py": z_py, "pz": z_pz,
        "energy": z_e,
        "mass": kin.invariant_mass(z_px, z_py, z_pz, z_e),
        "recoil_mass": kin.invariant_mass(-z_px, -z_py, -z_pz, ecm - z_e),
    }

    return z_p4, best_l1, best_l2, best_idx1, best_idx2, has_z


def build_h_candidate(h_leptons, photons):
    """
    Build the H -> l l gamma candidate from the remaining leptons and photons.

    Uses get_best_photon_idx logic from ZHfunctions.h:
    if >1 photon, pick the one whose llgamma mass is closest to 125 GeV.

    Returns p4 dict and the chosen photon.
    """
    if ak.any(ak.num(photons, axis=1) == 0):
        # caller should pre-filter events with at least one photon
        pass

    l1 = h_leptons[:, 0]
    l2 = h_leptons[:, 1]

    ll_px = l1.px + l2.px
    ll_py = l1.py + l2.py
    ll_pz = l1.pz + l2.pz
    l1_e  = l1.energy
    l2_e  = l2.energy
    ll_e  = l1_e + l2_e

    # For each photon candidate compute llg mass
    g_px = photons.px
    g_py = photons.py
    g_pz = photons.pz
    g_e  = photons.energy

    h_px = ll_px[:, None] + g_px
    h_py = ll_py[:, None] + g_py
    h_pz = ll_pz[:, None] + g_pz
    h_e  = ll_e[:, None]  + g_e

    h_mass = kin.invariant_mass(h_px, h_py, h_pz, h_e)
    best_g = ak.argmin(np.abs(h_mass - M_H), axis=1, keepdims=True)

    chosen_photon = ak.firsts(photons[best_g])
    final_px = ll_px + chosen_photon.px
    final_py = ll_py + chosen_photon.py
    final_pz = ll_pz + chosen_photon.pz
    final_e  = ll_e  + chosen_photon.energy

    h_p4 = {
        "px": final_px, "py": final_py, "pz": final_pz,
        "energy": final_e,
        "mass": kin.invariant_mass(final_px, final_py, final_pz, final_e),
    }

    return h_p4, chosen_photon
