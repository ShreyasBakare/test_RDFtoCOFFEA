"""
Phase 0: probe the EDM4hep ROOT file to confirm collection names and schema version.

Run on lxplus:
    python probe/probe_schema.py

Tells you:
    - all branch names in the events tree
    - which schema class to use (FCCSchema vs FCCSchema_edm4hep1)
    - whether MCRecoAssociations exist
    - what the lepton/photon collections look like
"""

import sys

FILE = (
    "/eos/user/s/sbakare/FCC/Samples_FCCee/"
    "generation/DelphesEvents/localSamples/IDEA/Higgs/EWK_Dalitz_Decay/"
    "240GeV_ZH/1_Zll_Hllg/mgp8_ee_ZH_Zll_Hllg_ecm240.root"
)

try:
    import uproot
except ImportError:
    sys.exit("uproot not found. Run: pip install --user uproot")


def section(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print('='*60)


with uproot.open(FILE) as f:
    tree = f["events"]
    keys = sorted(tree.keys())

    section("All branches")
    for k in keys:
        print(k)

    section("Relation branches (index arrays)")
    for k in keys:
        if ".index" in k or "#" in k:
            print(k)

    section("MC particle collection")
    for k in keys:
        if any(x in k for x in ["Particle", "MCParticle", "particle"]):
            print(k)

    section("Reco / lepton / photon collections")
    for k in keys:
        if any(x in k for x in ["Reconstructed", "Muon", "Electron", "Photon"]):
            print(k)

    section("MCRecoAssociations")
    for k in keys:
        if any(x in k.lower() for x in ["assoc", "mcreco", "recomc"]):
            print(k)
    else:
        print("(none found — will use deltaR matching for MC truth)")

    section("Schema version guess")
    old_style = any("_Particle_" in k for k in keys)
    new_style = any("MCParticles" in k for k in keys)
    if old_style:
        print("Branch names look like pre-edm4hep1 → use FCCSchema")
    elif new_style:
        print("Branch names look like edm4hep1+ → use FCCSchema_edm4hep1")
    else:
        print("Cannot determine schema from branch names alone")

    section("First 3 events: Particle.PDG (quick sanity check)")
    pdg = tree["Particle/Particle.PDG"].array(entry_stop=3)
    for i, evt in enumerate(pdg):
        print(f"  event {i}: {evt.to_list()[:10]} ...")
