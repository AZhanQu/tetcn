"""Dec 21: training speed per dataset on matched settings (network arm, finished ok): seconds per epoch, epochs run,
best epoch, per device. Ratios are medians over settings of (dataset median / TLS median)."""
import json,statistics as st,collections,os
DS=("cc25","tls_year22","quic22")
D=collections.defaultdict(lambda: collections.defaultdict(list)); meta={}
for ds in DS:
    for l in open(f"studies/final_{ds}/trials.jsonl"):
        try: r=json.loads(l)
        except ValueError: continue
        t=r["tags"]
        if t.get("arm")!="network": continue
        i=r["id"]; p=f"trials/{i[:2]}/{i}/result.json"
        if not os.path.exists(p): continue
        x=json.load(open(p))
        if x.get("status")!="ok": continue
        res=x["result"]; dev="gpu" if x.get("device","").startswith("cuda") else "cpu"
        if not res.get("epochs_run"): continue
        k=(t["variant"],t["budget"],t["context"],dev)
        D[ds][k].append((res["fit_seconds"]/res["epochs_run"],res["epochs_run"],res["best_epoch"],res["fit_seconds"]))
        meta[ds]=(res["train_windows"],res["steps_per_epoch"])
print("train windows / steps per epoch:",meta)
for ds in DS:
    n=sum(len(v) for v in D[ds].values()); print(ds,"fits",n, "cpu",sum(len(v) for k,v in D[ds].items() if k[3]=="cpu"),"gpu",sum(len(v) for k,v in D[ds].items() if k[3]=="gpu"))
def med(l,j): return st.median(x[j] for x in l)
for dev in ("cpu","gpu"):
  for ds in ("cc25","quic22"):
    keys=[k for k in D["tls_year22"] if k[3]==dev and k in D[ds] and len(D[ds][k])>=5 and len(D["tls_year22"][k])>=5]
    if not keys: continue
    r=[med(D[ds][k],0)/med(D["tls_year22"][k],0) for k in keys]
    e=[med(D[ds][k],1)-med(D["tls_year22"][k],1) for k in keys]
    b=[med(D[ds][k],2)-med(D["tls_year22"][k],2) for k in keys]
    f=[med(D[ds][k],3)/med(D["tls_year22"][k],3) for k in keys]
    print(f"{dev} {ds} vs tls: settings {len(keys)}; s/epoch ratio median {st.median(r):.2f} (IQR {st.quantiles(r,n=4)[0]:.2f}-{st.quantiles(r,n=4)[2]:.2f}); fit time ratio {st.median(f):.2f}; epochs run diff {st.median(e):+.0f}; best epoch diff {st.median(b):+.0f}")
for ds in DS:
    for dev in ("cpu","gpu"):
        L=[x for k,v in D[ds].items() if k[3]==dev for x in v]
        if L: print(ds,dev,"median epochs run",st.median(x[1] for x in L),"best epoch",st.median(x[2] for x in L), "share stopped early %.0f%%"%(100*sum(x[1]<120 for x in L)/len(L)))
for b in (10000,100000,1000000,10000000):
  for dev in ("cpu","gpu"):
    row=[]
    for ds in DS:
        L=[x for k,v in D[ds].items() if k[1]==b and k[3]==dev for x in v]
        row.append(f"{ds} {st.median(x[0] for x in L):.1f}s/ep n={len(L)}" if L else f"{ds} -")
    print(b,dev," | ".join(row))
