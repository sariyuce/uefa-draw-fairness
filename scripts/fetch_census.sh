#!/bin/bash
# Download the Holt-Royle census of vertex-transitive graphs on 36 vertices (Zenodo 4010122)
# and extract the 8-regular file. Checksums are those of the copies used for the paper.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/census
TAR=data/census/alltrans36.tar
GZ="data/census/alltrans36_k=08.gz"
if [ ! -f "$TAR" ]; then
  curl -L --fail -o "$TAR" "https://zenodo.org/records/4010122/files/alltrans36.tar?download=1"
fi
echo "7d67c183842cb4fd91b91f0cb9bbb1d220aecd2b0b709ae2ef8a1324a5918973  $TAR" | shasum -a 256 -c -
[ -f "$GZ" ] || tar xf "$TAR" -C data/census "alltrans36_k=08.gz"
echo "b4f1d54172efd2946ec371d5ec688bf7f5eba7f9bcf4a5a4210beeba38a33d0c  $GZ" | shasum -a 256 -c -
