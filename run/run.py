"""
Top-level runner for the ZH -> Z(ll) H(llgamma) coffea analysis.

Usage on lxplus:
    source env/setup.sh
    python run/run.py

Output: histograms saved to output/histograms.pkl
"""

import os
import sys
import pickle

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from coffea.nanoevents import NanoEventsFactory
from schema.fcc import FCCSchema_edm4hep1 as FCCSchema
from analysis.processor import ZHProcessor


SAMPLES = {
    "signal": (
        "/eos/user/s/sbakare/FCC/Samples_FCCee/"
        "generation/DelphesEvents/localSamples/IDEA/Higgs/EWK_Dalitz_Decay/"
        "240GeV_ZH/1_Zll_Hllg/mgp8_ee_ZH_Zll_Hllg_ecm240.root"
    ),
}

USE_MC_KINEMATICS = False


if __name__ == "__main__":
    proc = ZHProcessor(use_mc_kinematics=USE_MC_KINEMATICS)
    all_out = {}

    for sample_name, filepath in SAMPLES.items():
        print(f"Processing {sample_name}: {filepath}")
        events = NanoEventsFactory.from_root(
            filepath,
            schemaclass=FCCSchema,
            treepath="events",
        ).events()

        out = proc.process(events)
        all_out[sample_name] = out
        print(f"  done.")

    os.makedirs("output", exist_ok=True)
    with open("output/histograms.pkl", "wb") as f:
        pickle.dump(all_out, f)

    print("\nDone. Histograms written to output/histograms.pkl")
    for sample_name, hists in all_out.items():
        print(f"  {sample_name}:")
        for name, h in hists.items():
            print(f"    {name}: {h.sum()} entries")
