#!/bin/bash
set -eu
cd "$(dirname "$0")"
g++ -std=c++17 -fopenmp -ffast-math -march=native -mprefer-vector-width=512 -fPIC -shared -O3 attention.cpp -o attention.so
