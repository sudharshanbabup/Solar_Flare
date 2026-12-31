#!/bin/bash
DATA_ROOT="$(cd "$(dirname "$0")/../.." && pwd)/data"
B=https://www.ncei.noaa.gov/data/goes-space-environment-monitor/access/science/xrs
: > $DATA_ROOT/c23/urls.txt
for spec in "goes08 1996 2003" "goes10 1998 2009" "goes12 2003 2007"; do set -- $spec
  for y in $(seq $2 $3); do for m in 01 02 03 04 05 06 07 08 09 10 11 12; do
    curl -s --retry 3 --max-time 60 $B/$1/xrsf-l2-avg1m_science/$y/$m/ | grep -o 'href="sci[^"]*\.nc"' | cut -d'"' -f2 | sed "s#^#$B/$1/xrsf-l2-avg1m_science/$y/$m/#" >> $DATA_ROOT/c23/urls.txt
  done; done; done
cd $DATA_ROOT/c23/xrs && cat ../urls.txt | xargs -P 8 -n 1 curl -s -O --retry 3 --max-time 120
cd $DATA_ROOT/c23/list && for y in $(seq 1995 2017); do curl -s --retry 3 -O https://www.ngdc.noaa.gov/stp/space-weather/solar-data/solar-features/solar-flares/x-rays/goes/xrs/goes-xrs-report_$y.txt; done
echo C23DONE
