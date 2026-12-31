#!/bin/bash
DATA_ROOT="$(cd "$(dirname "$0")/../.." && pwd)/data"
B=https://www.ngdc.noaa.gov/stp/space-weather/swpc-products/daily_reports/reports_solar_geophysical_activity
: > $DATA_ROOT/swpc/urls.txt
for y in $(seq 1996 2025); do for m in 01 02 03 04 05 06 07 08 09 10 11 12; do
  curl -s --retry 3 --max-time 60 $B/$y/$m/ | grep -o 'href="[^"/?]*RSGA[^"]*"' | cut -d'"' -f2 | sed "s#^#$B/$y/$m/#" >> $DATA_ROOT/swpc/urls.txt
done; done
mkdir -p $DATA_ROOT/swpc/rsga && cd $DATA_ROOT/swpc/rsga && cat ../urls.txt | xargs -P 8 -n 1 curl -s -O --retry 3 --max-time 60
echo SWPCDONE
