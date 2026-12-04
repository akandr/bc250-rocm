#!/bin/bash
cd /root/sysfrag-validate/d2h-ship
export PY=/root/torchvenv/bin/python
PLANT=1 PASSES=1 SEED=7 $PY scripts/sysfrag_d2h_check.py > plant.json 2> plant.err; echo "plant exit $?"
N=8 CHECK=scripts/sysfrag_d2h_check.py OUT=ab-d2h scripts/sysfrag_ab.sh
N=8 OUT=ab-h2d scripts/sysfrag_ab.sh
echo SHIP-DONE
