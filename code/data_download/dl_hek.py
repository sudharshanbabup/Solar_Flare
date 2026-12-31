import json, subprocess, pandas as pd, time
out=[]; keys=["event_peaktime","event_starttime","event_endtime","fl_goescls","ar_noaanum","hgs_x","hgs_y","frm_name"]
for m0 in pd.date_range("2017-06-01","2024-12-01",freq="MS"):
    m1=m0+pd.offsets.MonthBegin(1); page=1
    while True:
        u=("https://www.lmsal.com/hek/her?cosec=2&cmd=search&type=column&event_type=fl"
           f"&event_starttime={m0:%Y-%m-%dT%H:%M:%S}&event_endtime={m1:%Y-%m-%dT%H:%M:%S}"
           "&event_coordsys=helioprojective&x1=-1200&x2=1200&y1=-1200&y2=1200"
           "&param0=FRM_NAME&op0==&value0=SSW%20Latest%20Events&result_limit=500&page="+str(page)+
           "&return="+",".join(keys))
        for tr in range(5):
            r=subprocess.run(["curl","-s","--max-time","120",u],capture_output=True,text=True).stdout
            try: d=json.loads(r)["result"]; break
            except Exception: time.sleep(5); d=None
        if d is None: print("FAIL",m0,page,flush=True); break
        out+= [{k:e.get(k) for k in keys} for e in d]
        if len(d)<500: break
        page+=1
    print(m0.date(), len(out), flush=True)
json.dump(out,open("../data/hek/hek_ssw_flares.json","w"))
print("HEKDONE",len(out))
