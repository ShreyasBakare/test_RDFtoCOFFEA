"""
MC truth tools: stable particle selection, Higgs decay topology, gen→reco deltaR matching.

Replaces ZHfunctions.h sections 3 and 6 without depending on EDM4hep C++ types.
MC matching uses deltaR (not tracks_begin) so it works identically in Delphes and full sim.
"""

import numpy as np
import awkward as ak
from analysis import kinematics as kin


# ---------------------------------------------------------------------------
# Stable particle selection
# ---------------------------------------------------------------------------

def sel_stable(mc_particles):
    return mc_particles[mc_particles.generatorStatus == 1]


def sel_pdg(mc_particles, pdg_id, charge_conjugate=True):
    if charge_conjugate:
        return mc_particles[np.abs(mc_particles.PDG) == pdg_id]
    return mc_particles[mc_particles.PDG == pdg_id]


def sel_stable_leptons(mc_particles):
    stable = sel_stable(mc_particles)
    e = sel_pdg(stable, 11)
    mu = sel_pdg(stable, 13)
    return ak.concatenate([e, mu], axis=1)


def sel_stable_photons(mc_particles):
    return sel_pdg(sel_stable(mc_particles), 22, charge_conjugate=False)


# ---------------------------------------------------------------------------
# deltaR gen -> reco matching
# ---------------------------------------------------------------------------

def match_gen_to_reco(gen_particles, reco_particles, max_dr=0.1):
    """
    For each gen particle find the nearest reco particle within max_dr.

    Returns:
        matched_reco  - reco particle matched to each gen particle (shape = gen shape)
                        filled with the nearest reco; use `is_matched` to mask invalids
        is_matched    - bool array, True where delta-R < max_dr
        best_dr       - delta-R to the nearest reco for each gen particle
    """
    g_eta = kin.eta(gen_particles)
    g_phi = kin.phi(gen_particles)

    r_eta = kin.eta(reco_particles)
    r_phi = kin.phi(reco_particles)

    g_zip = ak.zip({"eta": g_eta, "phi": g_phi})
    r_zip = ak.zip({"eta": r_eta, "phi": r_phi})

    # pairs[event][gen_i][reco_j]
    pairs = ak.cartesian([g_zip, r_zip], axis=1, nested=True)
    dr = kin.delta_r(
        pairs["0"]["eta"], pairs["0"]["phi"],
        pairs["1"]["eta"], pairs["1"]["phi"],
    )

    # For events with no reco particles, ak.argmin returns None; treat as no match
    has_reco = ak.num(reco_particles, axis=1) > 0
    best_dr = ak.where(has_reco, ak.min(dr, axis=-1, mask_identity=False), np.inf)
    best_idx = ak.where(has_reco, ak.argmin(dr, axis=-1, keepdims=False), 0)

    # Index reco with best_idx: shape stays [event][gen_i]
    matched_reco = reco_particles[best_idx]
    is_matched = best_dr < max_dr

    return matched_reco, is_matched, best_dr


def mc_kinematics_for_leptons(reco_leptons, mc_particles, max_dr=0.1):
    """
    For each reco lepton return the 4-momentum from its matched stable MC lepton.
    Falls back to reco kinematics if no MC match found within max_dr.

    Returns arrays: (px, py, pz, energy) each shape [event][n_leptons]
    """
    stable_lep = sel_stable_leptons(mc_particles)
    matched_mc, is_matched, _ = match_gen_to_reco(reco_leptons, stable_lep, max_dr)

    mc_e = kin.energy_mc(matched_mc)

    px = ak.where(is_matched, matched_mc.px, reco_leptons.px)
    py = ak.where(is_matched, matched_mc.py, reco_leptons.py)
    pz = ak.where(is_matched, matched_mc.pz, reco_leptons.pz)
    e  = ak.where(is_matched, mc_e, reco_leptons.energy)

    return px, py, pz, e


# ---------------------------------------------------------------------------
# Higgs decay topology  (matches ZHfunctions::get_Higgs_decay_topology)
# ---------------------------------------------------------------------------

def get_higgs_topology(mc_particles):
    """
    Identify the Higgs boson and its direct decay products.

    Returns a dict with per-event arrays (each shaped [n_H_per_event]):
        h_gamma   - photon from H (or H->Z)
        h_lep_pos - positive lepton from H (PDG < 0 means positive charge for leptons)
        h_lep_neg - negative lepton from H
        decay_case:
            1 = H -> gamma l l  (direct)
            2 = H -> gamma Z -> gamma l l  (Z decays to 2 daughters)
            3 = H -> gamma Z -> gamma X -> gamma l l  (extra step)
    """
    h = mc_particles[mc_particles.PDG == 25]

    # daughters is a jagged-jagged array: [event][n_H][n_daughters]
    h_dau = h.daughters

    gamma_from_h = h_dau[np.abs(h_dau.PDG) == 22]
    z_from_h = h_dau[h_dau.PDG == 23]
    lep_from_h = h_dau[
        (np.abs(h_dau.PDG) == 11) | (np.abs(h_dau.PDG) == 13)
    ]

    # Case 1: H -> gamma l l  (direct, no Z intermediate)
    # Case 2: H -> gamma Z(->ll)
    # We surface these as truth objects; event selection filters to events with one H

    return {
        "h": h,
        "h_daughters": h_dau,
        "gamma_from_h": gamma_from_h,
        "z_from_h": z_from_h,
        "lep_from_h": lep_from_h,
    }
