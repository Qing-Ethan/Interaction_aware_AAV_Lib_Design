#!/usr/bin/env bash
set -euo pipefail

# Ubuntu 22.04/24.04
sudo apt-get update
sudo apt-get install -y build-essential git wget curl python3 python3-venv python3-dev \
    mafft hmmer libopenblas-dev liblapack-dev

mkdir -p "$HOME/opt" "$HOME/venvs"
cd "$HOME/opt"

if [ ! -d plmc ]; then
    git clone https://github.com/debbiemarkslab/plmc.git
fi
cd plmc
make clean || true
make all-openmp32

python3 -m venv "$HOME/venvs/aav-vr-coupling"
source "$HOME/venvs/aav-vr-coupling/bin/activate"
python -m pip install --upgrade pip setuptools wheel
python -m pip install biopython numpy pandas scipy matplotlib seaborn pyyaml

echo
echo "Installation complete."
echo "Activate: source ~/venvs/aav-vr-coupling/bin/activate"
echo "PLMC: $HOME/opt/plmc/bin/plmc"
echo "MAFFT: $(command -v mafft)"
"$HOME/opt/plmc/bin/plmc" -h | head -n 8
