#!/bin/bash
DATA_ROOT="$(cd "$(dirname "$0")/../.." && pwd)/data"
# GOES XRS 1 min averages (NCEI legacy csv, 1976 to 1996) and NOAA flare lists for cycles 21 and 22
B=https://www.ncei.noaa.gov/data/goes-space-environment-monitor/access/avg; O=$DATA_ROOT/old
: > $O/urls.txt
one(){ y=$1; m=$2; for s in $(curl -s --retry 3 --max-time 60 $B/$y/$m/ | grep -oE 'href="(goes|sms)[0-9]+/' | cut -d'"' -f2); do
  curl -s --retry 3 --max-time 60 $B/$y/$m/${s}csv/ | grep -oE 'href="[^"]*xrs_1m_[0-9]{8}_[0-9]{8}\.csv"' | cut -d'"' -f2 | sed "s#^#$B/$y/$m/${s}csv/#"; done; }
export -f one; export B
for y in $(seq 1976 1996); do for m in 01 02 03 04 05 06 07 08 09 10 11 12; do echo "$y $m"; done; done | xargs -P 8 -L 1 bash -c 'one $0 $1' >> $O/urls.txt
cd $O/xrs && sort -u ../urls.txt | xargs -P 8 -n 1 curl -s -O --retry 3 --max-time 200
cd $O/list && for y in $(seq 1975 1996); do curl -s --retry 3 -O https://www.ngdc.noaa.gov/stp/space-weather/solar-data/solar-features/solar-flares/x-rays/goes/xrs/goes-xrs-report_$y.txt; done
echo OLDDONE
