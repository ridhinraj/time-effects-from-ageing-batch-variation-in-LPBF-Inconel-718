#!/bin/sh
python3 ./recover2.py $1 $2 $3 $4 ../runs/ens_chain5.pkl ../runs/ens_iso3.pkl ../runs/$5.npz 200 > ../runs/$5.out 2>&1
