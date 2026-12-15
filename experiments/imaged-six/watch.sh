#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
until test -f last;do
   if grep -qE '^Traceback|^RuntimeError:' bank.log;then tail -18 bank.log; exit 1;fi
   sleep 4
done
if ! grep -q '^finished train 0 ' bank.log;then tail -20 bank.log; exit 1;fi
test -s results/F.json
touch done
bash replay.sh
