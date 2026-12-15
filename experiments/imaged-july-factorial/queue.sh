#!/bin/bash
set -eu
cd "$(dirname "$0")"
while [ "$(find fits/fold0 -name done|wc -l)" -lt 8 ]; do
    sleep 5
done
bash follow.sh
