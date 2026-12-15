#!/bin/bash
set -eu
sed 's/MODE(4,8,8)/MODE(5,4,16) MODE(3,1,4)/' ../imaged-window/attention.cpp > local.cpp
g++ -std=c++17 -fopenmp -ffast-math -march=native -mprefer-vector-width=512 -fPIC -shared -O3 local.cpp -o local.so
