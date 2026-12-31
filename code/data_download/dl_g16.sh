#!/bin/bash
DATA_ROOT="$(cd "$(dirname "$0")/../.." && pwd)/data"
B=https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes/goes16/l2/data
for prod in avg1m flsum; do
  : > $DATA_ROOT/goes16/urls_$prod.txt
  for y in 2017 2018 2019 2020 2021 2022 2023 2024; do for m in 01 02 03 04 05 06 07 08 09 10 11 12; do
    [ "$y$m" \< "201707" ] && continue
    curl -s --retry 3 --max-time 60 $B/xrsf-l2-${prod}_science/$y/$m/ | grep -o "href=\"sci[^\"]*\.nc\"" | cut -d'"' -f2 | sed "s#^#$B/xrsf-l2-${prod}_science/$y/$m/#" >> $DATA_ROOT/goes16/urls_$prod.txt
  done; done
  cd $DATA_ROOT/goes16/$prod && cat ../urls_$prod.txt | xargs -P 8 -n 1 curl -s -O --retry 3 --max-time 120
done
echo G16DONE
