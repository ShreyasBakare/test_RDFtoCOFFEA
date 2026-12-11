#!/usr/bin/env bash
# Source this on lxplus before running anything:
#   source env/setup.sh

source /cvmfs/sw.hsf.org/key4hep/setup.sh

# Install extra packages to a local target directory.
PKG_DIR="${HOME}/.local/zh-coffea-pkgs"
mkdir -p "${PKG_DIR}"

pip install --quiet --target="${PKG_DIR}" uproot awkward coffea

# coffea-fcc-analyses has no setup.py/pyproject.toml — clone it directly
FCC_SCHEMA_DIR="${HOME}/.local/coffea-fcc-analyses"
if [ ! -d "${FCC_SCHEMA_DIR}/.git" ]; then
    git clone --depth=1 https://github.com/prayagyadav/coffea-fcc-analyses.git "${FCC_SCHEMA_DIR}"
else
    git -C "${FCC_SCHEMA_DIR}" pull --quiet
fi

# Patch FCCSchema to skip unknown non-Data edm4hep structs
python3 -c "
path = '${FCC_SCHEMA_DIR}/scripts/schema/fcc.py'
with open(path) as f: code = f.read()
old = 'raise RuntimeError(\"Unknown datatype:\", datatype)'
new = 'mixins[name] = \"NanoCollection\"  # skip unknown non-Data edm4hep structs'
with open(path, 'w') as f: f.write(code.replace(old, new))
"

export PYTHONPATH="${PKG_DIR}:${FCC_SCHEMA_DIR}/scripts:$(pwd):${PYTHONPATH}"
echo "Environment ready. Packages in ${PKG_DIR}, schema in ${FCC_SCHEMA_DIR}/scripts"
