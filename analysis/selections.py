"""
Reco-level selection functions matching ZHfunctions.h:
    sel_absCosTheta, coneIsolation, sel_p_min, sort_by_pt
"""

import numpy as np
import awkward as ak
from analysis import kinematics as kin


def sel_p_min(particles, p_min):
    return particles[kin.p_mag(particles) > p_min]


def sel_abs_cos_theta(particles, max_cos_theta):
    return particles[np.abs(kin.cos_theta(particles)) < max_cos_theta]


def sort_by_pt(particles):
    return particles[ak.argsort(kin.pt(particles), axis=1, ascending=False)]


def cone_isolation(targets, all_rp, dr_min=0.01, dr_max=0.4):
    """
    Returns an array of iso values with the same shape as targets.
    Matches ZHfunctions::coneIsolation exactly.
    """
    t_eta = kin.eta(targets)
    t_phi = kin.phi(targets)
    t_p = kin.p_mag(targets)

    r_eta = kin.eta(all_rp)
    r_phi = kin.phi(all_rp)
    r_p = kin.p_mag(all_rp)

    t_zip = ak.zip({"eta": t_eta, "phi": t_phi})
    r_zip = ak.zip({"eta": r_eta, "phi": r_phi, "p": r_p})

    # pairs[event][target_i][rp_j]
    pairs = ak.cartesian([t_zip, r_zip], axis=1, nested=True)

    dr = kin.delta_r(
        pairs["0"]["eta"], pairs["0"]["phi"],
        pairs["1"]["eta"], pairs["1"]["phi"],
    )
    in_cone = (dr > dr_min) & (dr < dr_max)
    sum_p = ak.sum(pairs["1"]["p"] * in_cone, axis=-1)

    return ak.where(t_p > 0, sum_p / t_p, ak.zeros_like(t_p))


def sel_isolation(particles, iso_values, max_iso):
    return particles[iso_values < max_iso]
