#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
python draw_flow.py
for n in inverse-flow inside-g; do
    inkscape "$n.svg" --export-width=2320 --export-filename="$n.png"
    inkscape "$n.svg" --export-width=1160 --export-filename="/tmp/$n.png"
done
