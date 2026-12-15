#!/bin/bash
set -eu
cd "$(dirname "$0")"
g++ -O3 -ffast-math -march=native -std=c++17 -fPIC -shared local.cpp -l:libfftw3f.so.3 -o patch_core.so
