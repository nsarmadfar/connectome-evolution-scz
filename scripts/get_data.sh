#!/usr/bin/env bash
# Downloads the open data this project uses into data/raw (about 260 MB).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw

# ENIGMA Toolbox: HCP group connectomes, ENIGMA summary statistics,
# fsaverage5 surfaces and Desikan-Killiany annotation files (BSD-3 licence)
if [ ! -d data/raw/ENIGMA ]; then
  git clone --depth 1 https://github.com/MICA-MNI/ENIGMA.git data/raw/ENIGMA
fi

# Allen Human Brain Atlas, parcellated to Desikan-Killiany by the ENIGMA team
if [ ! -f data/raw/ahba_dk_stable_r0.2.csv ]; then
  curl -L -o data/raw/ahba_dk_stable_r0.2.csv \
    https://raw.githubusercontent.com/saratheriver/enigma-extra/master/ahba/allgenes_stable_r0.2.csv
fi
echo "done"
