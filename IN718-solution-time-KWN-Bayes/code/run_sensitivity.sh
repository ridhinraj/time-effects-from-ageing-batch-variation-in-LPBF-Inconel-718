#!/bin/sh
# args: RMIN DTB QLO DROP model nlive seed out   ('-' = default)
[ "$1" != - ] && export RMIN=$1; [ "$2" != - ] && export DTB=$2; [ "$3" != - ] && export QLO=$3; [ "$4" != - ] && export DROP=$4
python3 ./infer6.py $5 ../runs/ens_chain5.pkl ../runs/ens_iso3.pkl ../runs/$8.npz $6 $7 > ../runs/$8.out 2>&1
