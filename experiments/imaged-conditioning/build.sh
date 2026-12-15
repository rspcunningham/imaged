#!/bin/sh
set -eu
cd "$(dirname "$0")"
g++ -O3 -funroll-loops -ffast-math -march=native -fPIC -shared -std=c++17 tangent.cpp -l:libfftw3f.so.3 -o tangent.so
