# Solar_Flare

Code for "Miss Rate Control Under Delayed Labels for Onboard Solar Flare Alerting Across Solar Cycles 24 and 25".

## Setup

```bash
git clone https://github.com/sudharshanbabup/Solar_Flare.git
cd Solar_Flare
pip install -r requirements.txt
```

Run all commands below from `code/`.

## Quick run (no download, about 1 minute)

```bash
python3 reproduce.py       # miss rate / false alarm rate of every method
python3 tests_theory.py    # numerical checks of the bounds
```

## Full run

1. Create the data folders and download the public data.

```bash
mkdir -p ../data/{raw,proc,proc18,c25,hek,jsoc,goes16/{avg1m,flsum},c23/{xrs,list},old/{xrs,list},swpc/rsga,new/{avg1m,flsum}}
curl -L -o ../data/raw/addenda.tar.gz https://dataverse.harvard.edu/api/access/datafile/3642452
curl -L -o ../data/raw/SWAN.tar.gz https://dataverse.harvard.edu/api/access/datafile/3642432
tar xzf ../data/raw/addenda.tar.gz -C ../data/raw
tar xzf ../data/raw/SWAN.tar.gz -C ../data/raw
for f in jsoc g16 c23 c21_c22 swpc 2025_2026; do bash data_download/dl_$f.sh; done
python3 data_download/dl_hek.py
```

2. Build the datasets.

```bash
python3 build_dataset.py
python3 build_events.py
python3 make_proc18.py ../data/proc ../data/proc18
python3 goes16_prep.py
python3 jsoc_load.py
python3 c25_check.py
python3 xrs_qmap_fit.py
python3 c25_build.py
python3 c23_build.py
python3 c2122_build.py
python3 swpc_parse.py
python3 new_build.py
```

3. Train (or skip training and run `python3 predict_swan.py` to use the stored models).

```bash
export DATA=../data/proc18 RAW=../data/raw EXT=1
bash run_train_all.sh
python3 eval_backbone.py
python3 experiments.py hybrid
python3 predict_c25.py
python3 eval_backbone.py
```

4. Run the experiments, tables and figures.

```bash
bash run_all_experiments.sh
python3 summarize.py
python3 make_tables.py
python3 export_figs.py
bash ../matlab/render.sh    # or in MATLAB: matlab_fig_1
```

5. Edge timing.

```bash
python3 edge.py export
python3 edge.py bench
```
