#!/bin/bash
DATA_ROOT="$(cd "$(dirname "$0")/../.." && pwd)/data"
# Hourly SHARP keywords (hmi.sharp_cea_720s) from JSOC, July 2017 to December 2024, one gzipped JSON per month
O=$DATA_ROOT/jsoc; mkdir -p $O
KEYS="T_REC,HARPNUM,NOAA_ARS,TOTUSJH,TOTBSQ,TOTPOT,TOTUSJZ,ABSNJZH,SAVNCPP,USFLUX,TOTFZ,MEANPOT,EPSZ,MEANSHR,SHRGT45,MEANGAM,MEANGBT,MEANGBZ,MEANGBH,MEANJZH,TOTFY,MEANJZD,MEANALP,TOTFX,EPSY,EPSX,R_VALUE,LAT_FWT,LON_FWT,CRLT_OBS,QUALITY"
for y in $(seq 2017 2024); do for m in 01 02 03 04 05 06 07 08 09 10 11 12; do
  f="$O/sharp_${y}${m}.json.gz"; [ -s "$f" ] && continue; [ "$y$m" \< "201707" ] && continue
  nd=$(python3 -c "import calendar;print(calendar.monthrange($y,int('$m'))[1])")
  for k in 1 2 3; do
    curl -s -m 600 -G "http://jsoc.stanford.edu/cgi-bin/ajax/jsoc_info" --data-urlencode "op=rs_list" \
      --data-urlencode "ds=hmi.sharp_cea_720s[][${y}.${m}.01_00:00_TAI/${nd}d@1h]" --data-urlencode "key=$KEYS" | gzip > "$f.tmp"
    if [ $(wc -c < "$f.tmp") -gt 2000 ]; then mv "$f.tmp" "$f"; break; fi; sleep 20
  done
done; done
