#!/bin/sh
set -eu
cd "$(dirname "$0")"
g++ -O3 -fno-math-errno -ffast-math -march=native -shared -fPIC -std=c++17 fast.cpp -fopenmp -l:libfftw3f_threads.so.3 -l:libfftw3f.so.3 -o fast_core.so
