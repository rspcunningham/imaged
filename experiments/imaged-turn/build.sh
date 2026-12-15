#!/bin/bash
set -eu
cd "$(dirname "$0")"
if [ ! -f support/parent/local.cpp ]; then
    cd ../imaged-direction
    exec bash build.sh
fi
g++ -std=c++17 -fopenmp -ffast-math -march=native -mprefer-vector-width=512 -fPIC -shared -O3 support/parent/local.cpp -o support/parent/local.so
