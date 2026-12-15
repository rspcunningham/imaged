#!/bin/sh
set -eu
cd "$(dirname "$0")"
g++ -O3 -fno-math-errno -ffast-math -march=native -shared -fPIC -std=c++17 fast.cpp -l:libfftw3f.so.3 -o fast_core.so
g++ -O3 -fno-math-errno -ffast-math -march=native -shared -fPIC -std=c++17 predict.cpp -l:libfftw3f.so.3 -o predict.so
