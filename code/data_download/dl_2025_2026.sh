#!/bin/bash
DATA_ROOT="$(cd "$(dirname "$0")/../.." && pwd)/data"
# GOES-18 and GOES-19 XRS science level 2 (1 min averages, flare summary) for 2025 and 2026, and SWPC RSGA reports
O=$DATA_ROOT/new
for prod in avg1m flsum; do : > $O/urls_$prod.txt
 for g in 19 18; do B=https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes/goes$g/l2/data/xrsf-l2-${prod}_science
  for y in 2025 2026; do for m in 01 02 03 04 05 06 07 08 09 10 11 12; do
   curl -s --retry 3 --max-time 60 $B/$y/$m/ | grep -oE 'href="sci[^"]*\.nc"' | cut -d'"' -f2 | sed "s#^#$B/$y/$m/#" >> $O/urls_$prod.txt; done; done; done
 cd $O/$prod && xargs -P 8 -n 1 curl -s -O --retry 3 --max-time 120 < ../urls_$prod.txt; done
B=https://www.ngdc.noaa.gov/stp/space-weather/swpc-products/daily_reports/reports_solar_geophysical_activity
: > $O/urls_swpc.txt
for y in 2025 2026; do for m in 01 02 03 04 05 06 07 08 09 10 11 12; do curl -s --retry 3 --max-time 60 $B/$y/$m/ | grep -oE 'href="[^"/?]*RSGA[^"]*"' | cut -d'"' -f2 | sed "s#^#$B/$y/$m/#" >> $O/urls_swpc.txt; done; done
cd $DATA_ROOT/swpc/rsga && xargs -P 8 -n 1 curl -s -O --retry 3 --max-time 60 < $O/urls_swpc.txt
echo NEWDONE
