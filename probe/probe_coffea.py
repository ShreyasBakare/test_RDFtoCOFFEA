"""
Phase 0.5: load with FCCSchema_edm4hep1 and check how collections are exposed.
Run on lxplus after source env/setup.sh:
    python probe/probe_coffea.py
"""

import sys, os
sys.path.insert(0, os.path.expanduser("~/.local/zh-coffea-pkgs"))

FILE = (
    "/eos/user/s/sbakare/FCC/Samples_FCCee/"
    "generation/DelphesEvents/localSamples/IDEA/Higgs/EWK_Dalitz_Decay/"
    "240GeV_ZH/1_Zll_Hllg/mgp8_ee_ZH_Zll_Hllg_ecm240.root"
)


def section(title):
    print(f"\n{'='*60}\n  {title}\n{'='*60}")


try:
    from coffea.nanoevents import NanoEventsFactory
    from schema.fcc import FCCSchema_edm4hep1
except ImportError as e:
    sys.exit(f"Import failed: {e}\nDid you run: source env/setup.sh ?")

print(f"Using schema: {FCCSchema_edm4hep1}")

events = NanoEventsFactory.from_root(
    FILE,
    schemaclass=FCCSchema_edm4hep1,
    treepath="events",
    entry_stop=100,
).events()

section("Top-level collections")
print(dir(events))

section("Test 1: events.Particle (MC)")
mc = events.Particle
print("fields:", mc.fields)
print("PDG event 0:", mc.PDG[0].to_list())
print("generatorStatus event 0:", mc.generatorStatus[0].to_list())

section("Test 2: events.Particle.daughters — resolved MC particles?")
try:
    dau = mc.daughters
    print("daughters fields:", dau.fields)
    print("daughters PDG event 0, particle 5:", dau[0][5].PDG.to_list())
except Exception as e:
    print(f"ERROR: {e}")

section("Test 3: events.Muon — full RP fields or just indices?")
try:
    muon = events.Muon
    print("Muon fields:", muon.fields)
    print("Muon count event 0:", len(muon[0]))
    if "momentum" in muon.fields:
        print("Muon momentum.x event 0:", muon[0].momentum.x.to_list())
    else:
        print("No momentum field — Muon only has indices, need manual RP lookup")
except Exception as e:
    print(f"events.Muon failed: {e}")

section("Test 4: manual muon resolution (always works)")
try:
    import uproot, awkward as ak
    with uproot.open(FILE) as f:
        tree = f["events"]
        rp_px    = tree["ReconstructedParticles/ReconstructedParticles.momentum.x"].array(entry_stop=3)
        muon_idx = tree["Muon_objIdx/Muon_objIdx.index"].array(entry_stop=3)
    print("RP momentum.x event 0 (first 5):", rp_px[0][:5].to_list())
    print("Muon indices event 0:", muon_idx[0].to_list())
    muon_px = rp_px[muon_idx]
    print("Muon momentum.x event 0 (via manual indexing):", muon_px[0].to_list())
except Exception as e:
    print(f"ERROR: {e}")

section("Test 5: events.RecoMCLink")
try:
    link = events.RecoMCLink
    print("RecoMCLink fields:", link.fields)
    print("n links event 0:", len(link[0]))
    print("weight event 0 (first 3):", link[0].weight[:3].to_list())
except Exception as e:
    print(f"events.RecoMCLink failed: {e}")

section("Test 6: raw RecoMCLink index arrays via uproot")
try:
    import uproot
    with uproot.open(FILE) as f:
        tree = f["events"]
        from_idx = tree["_RecoMCLink_from/_RecoMCLink_from.index"].array(entry_stop=3)
        to_idx   = tree["_RecoMCLink_to/_RecoMCLink_to.index"].array(entry_stop=3)
        weight   = tree["RecoMCLink/RecoMCLink.weight"].array(entry_stop=3)
    print("from (reco) indices event 0:", from_idx[0].to_list())
    print("to (MC) indices event 0:", to_idx[0].to_list())
    print("weights event 0:", weight[0].to_list())
    print(f"n associations per event: {[len(from_idx[i]) for i in range(3)]}")
except Exception as e:
    print(f"ERROR: {e}")
