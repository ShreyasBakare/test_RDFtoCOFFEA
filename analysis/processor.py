"""
coffea Processor for ZH -> Z(ll) H(llgamma) at sqrt(s) = 240 GeV, IDEA fast sim.

Collection access confirmed by probe/probe_coffea.py with FCCSchema_edm4hep1:
    MC truth   : events.Particle          fields: px, py, pz, mass, PDG, generatorStatus
    All reco   : events.ReconstructedParticles  fields: px, py, pz, energy, mass, charge
    Muons      : events.Muon_objIdx.index -> index into ReconstructedParticles
    Electrons  : events.Electron_objIdx.index
    Photons    : events.Photon_objIdx.index
    MC link    : events.RecoMCLink  fields: Link_from_ReconstructedParticles, Link_to_Particle
"""

import numpy as np
import awkward as ak
from coffea import processor
import hist

from analysis import kinematics as kin
from analysis import selections as sel
from analysis import mc_tools as mc
from analysis import resonance as res


# ---------------------------------------------------------------------------
# Selection thresholds — identical to ZHfunctions.h defaults
# ---------------------------------------------------------------------------
MU_P_MIN    = 2.0    # GeV
E_P_MIN     = 2.0    # GeV
G_P_MIN     = 17.0   # GeV
MU_COS_MAX  = 0.988
E_COS_MAX   = 0.988
G_COS_MAX   = 0.995
Z_LEP_P_MIN = 17.0   # GeV — applied inside build_z_candidate
ECM         = 240.0  # GeV


class ZHProcessor(processor.ProcessorABC):

    def __init__(self, use_mc_kinematics=False):
        self.use_mc_kinematics = use_mc_kinematics

    def process(self, events):
        # ----------------------------------------------------------------
        # COLLECTION ACCESS
        # Muon/Electron/Photon_objIdx are FCC-specific index collections;
        # the schema does not auto-resolve them so we index into RP manually.
        # ----------------------------------------------------------------
        mc_particles = events.Particle
        rp_all       = events.ReconstructedParticles
        muons_raw    = rp_all[events.Muon_objIdx.index]
        electrons_raw = rp_all[events.Electron_objIdx.index]
        photons_raw  = rp_all[events.Photon_objIdx.index]

        # ----------------------------------------------------------------
        # RECO OBJECT SELECTION
        # ----------------------------------------------------------------
        muons = sel.sel_abs_cos_theta(
            sel.sel_p_min(muons_raw, MU_P_MIN), MU_COS_MAX
        )
        electrons = sel.sel_abs_cos_theta(
            sel.sel_p_min(electrons_raw, E_P_MIN), E_COS_MAX
        )
        photons = sel.sel_abs_cos_theta(
            sel.sel_p_min(photons_raw, G_P_MIN), G_COS_MAX
        )

        muons    = sel.sort_by_pt(muons)
        electrons = sel.sort_by_pt(electrons)
        photons  = sel.sort_by_pt(photons)

        leptons = ak.concatenate([muons, electrons], axis=1)

        # ----------------------------------------------------------------
        # 4-MOMENTUM SOURCE: reco or MC-matched
        # ----------------------------------------------------------------
        if self.use_mc_kinematics:
            lep_px, lep_py, lep_pz, lep_e = mc.mc_kinematics_for_leptons(
                leptons, mc_particles
            )
        else:
            lep_px = leptons.px
            lep_py = leptons.py
            lep_pz = leptons.pz
            lep_e  = leptons.energy

        # ----------------------------------------------------------------
        # Z -> ll CANDIDATE
        # build_z_candidate returns the original lepton indices of the
        # chosen pair so we can remove them exactly — no deltaR guessing
        # ----------------------------------------------------------------
        z_p4, z_lep1, z_lep2, z_idx1, z_idx2, has_z = res.build_z_candidate(
            leptons, lep_px, lep_py, lep_pz, lep_e,
            ecm=ECM, p_lep_min=Z_LEP_P_MIN
        )

        # ----------------------------------------------------------------
        # H -> llgamma: remaining leptons + best photon
        # Remove Z leptons by their exact original indices
        # ----------------------------------------------------------------
        local_idx = ak.local_index(leptons, axis=1)
        z_mask    = (local_idx == z_idx1) | (local_idx == z_idx2)
        h_leptons = leptons[~z_mask]

        # ----------------------------------------------------------------
        # EVENT SELECTION MASK
        # ----------------------------------------------------------------
        n_lep    = ak.num(leptons, axis=1)
        sel_4lep = n_lep == 4
        sel_z    = has_z
        sel_hlep = ak.num(h_leptons, axis=1) == 2
        sel_phot = ak.num(photons, axis=1) >= 1

        final_sel = sel_4lep & sel_z & sel_hlep & sel_phot

        # Build H candidate only on selected events — no empty-event crashes
        h_p4, chosen_photon = res.build_h_candidate(
            h_leptons[final_sel], photons[final_sel]
        )

        # ----------------------------------------------------------------
        # HISTOGRAMS
        # ----------------------------------------------------------------
        out = {
            "m_ll": hist.Hist(
                hist.axis.Regular(100, 0, 200, name="m_ll", label="m(ll) [GeV]")
            ),
            "m_recoil": hist.Hist(
                hist.axis.Regular(100, 50, 200, name="m_recoil", label="m(recoil) [GeV]")
            ),
            "m_llg": hist.Hist(
                hist.axis.Regular(100, 0, 200, name="m_llg", label="m(llgamma) [GeV]")
            ),
            "n_leptons": hist.Hist(
                hist.axis.Regular(10, 0, 10, name="n_lep", label="N leptons")
            ),
            "cutflow": hist.Hist(
                hist.axis.StrCategory(
                    ["all", "4lep", "has_z", "has_h"],
                    name="cut", label="Cut"
                )
            ),
        }

        out["cutflow"].fill(cut="all",   weight=float(ak.count(n_lep)))
        out["cutflow"].fill(cut="4lep",  weight=float(ak.sum(sel_4lep)))
        out["cutflow"].fill(cut="has_z", weight=float(ak.sum(sel_4lep & sel_z)))
        out["cutflow"].fill(cut="has_h", weight=float(ak.sum(final_sel)))

        out["n_leptons"].fill(n_lep=ak.to_numpy(n_lep))

        # z_p4 is over all events; h_p4 is already filtered to final_sel
        out["m_ll"].fill(
            m_ll=ak.to_numpy(ak.fill_none(ak.flatten(z_p4["mass"][final_sel],     axis=None), 0.0))
        )
        out["m_recoil"].fill(
            m_recoil=ak.to_numpy(ak.fill_none(ak.flatten(z_p4["recoil_mass"][final_sel], axis=None), 0.0))
        )
        out["m_llg"].fill(
            m_llg=ak.to_numpy(ak.fill_none(ak.flatten(h_p4["mass"], axis=None), 0.0))
        )

        return out

    def postprocess(self, accumulator):
        return accumulator
