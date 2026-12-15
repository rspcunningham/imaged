#!/bin/bash
set -eu
until grep -q '^exit 0 ' bank.log; do sleep 2;done
bash replay.sh
