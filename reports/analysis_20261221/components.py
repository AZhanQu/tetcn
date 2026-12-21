"""Dec 21: do base models' chosen rates generalize to the hybrids built from them? For each hybrid decision, the
'component point' = each part at its base model's chosen rate (same dataset, budget, context; a causal hybrid's encoder
uses causal_transformer). Reports exact match, and the component point's gap below the hybrid's best (15-fit points)."""
import json,statistics as st,collections,os
BASE={"encoder":"transformer","gdn":"gdn","tcn":"tcn"}
def load(ds):
    dec={}
    for l in open(f"studies/final_{ds}/decisions.jsonl"):
        try: r=json.loads(l)
        except ValueError: continue
        dec[tuple(r["cell"])]=r
    raw=collections.defaultdict(list)
    for l in open(f"studies/final_{ds}/trials.jsonl"):
        try: r=json.loads(l)
        except ValueError: continue
        t=r["tags"]; cell=(t.get("variant"),t.get("budget"),t.get("context"))
        if t.get("arm")!="network" or cell not in dec or len(dec[cell]["rates"])<2: continue
        p=f"trials/{r['id'][:2]}/{r['id']}/result.json"
        if not os.path.exists(p): continue
        x=json.load(open(p))
        raw[(cell,tuple(t["lr_exponents"]))].append(x["result"]["evaluations"]["val"]["metrics"]["capture_balanced_macro_f1"] if x.get("status")=="ok" else -1.0)
    pts=collections.defaultdict(dict)
    for (cell,e),v in raw.items():
        if len(v)>=15:
            s=dec[cell]["start"]; pts[cell][tuple(round(a*3**b,6) for a,b in zip(s.values(),e))]=(st.mean(v),st.pstdev(v))
    return dec,pts
rows=[]
for ds in ("cc25","tls_year22","quic22"):
    dec,pts=load(ds)
    for cell,d in dec.items():
        name,b,c=cell
        if len(d["rates"])<2: continue
        causal=name.startswith("causal_")
        comp=[]; part_match=[]
        for g,r in d["rates"].items():
            base=BASE[g]
            if g=="encoder" and causal: base="causal_transformer"
            bd=dec.get((base,b,c))
            if not bd: comp=None; break
            comp.append(round(bd["rates"]["all"],6)); part_match.append((g, round(r,6)==round(bd["rates"]["all"],6), round(r/bd["rates"]["all"],3)))
        if comp is None: continue
        P=pts.get(cell,{}); ch=tuple(round(x,6) for x in d["rates"].values())
        gap=None
        if P and tuple(comp) in P:
            top=max(P,key=lambda k:P[k][0]); m,sd=P[top]; o=P[tuple(comp)][0]; gap=((m-o)/sd if sd else 0.0, m-o)
        rows.append((ds,name.replace("causal_","c"),b,c,tuple(comp)==ch,part_match,gap))
def summ(sel):
    g=[r for r in sel if r[6]]
    s=f"n={len(sel):3d} exact {sum(r[4] for r in sel):3d}"
    if g: s+=f" | component point run {len(g):3d}: within 1 SD {sum(r[6][0]<=1 for r in g):3d} ({100*sum(r[6][0]<=1 for r in g)/len(g):.0f}%), median gap {st.median(r[6][0] for r in g):.2f} SD, mean F1 loss {st.mean(r[6][1] for r in g):.4f}, worst {max(r[6][1] for r in g):.4f}"
    return s
print("ALL", summ(rows))
for ds in ("cc25","tls_year22","quic22"): print(ds, summ([r for r in rows if r[0]==ds]))
print()
for m in sorted(set(r[1] for r in rows)): print(f"{m:18s}", summ([r for r in rows if r[1]==m and r[0]!="cc25"]))
print()
for b in (10000,100000,1000000): print(b, summ([r for r in rows if r[2]==b and r[0]!="cc25"]))
print("\nper part (TLS/QUIC): share where the hybrid's part rate equals the base's, and ratio distribution")
pp=collections.defaultdict(list)
for r in rows:
    if r[0]=="cc25": continue
    for g,eq,ratio in r[5]: pp[(r[1],g)].append(ratio)
for k,v in sorted(pp.items()): print(k, "equal %d/%d"%(sum(abs(x-1)<0.01 for x in v),len(v)), "ratios", sorted(collections.Counter(v).items()))

print("\nPATTERN rule: encoder = base TE (cTE for causal), GDN part = GDN base / 3, TCN part = TCN base x3 in GDN hybrids, x1 in TETCN")
rows2=[]
for ds in ("cc25","tls_year22","quic22"):
    dec,pts=load(ds)
    for cell,d in dec.items():
        name,b,c=cell
        if len(d["rates"])<2: continue
        causal=name.startswith("causal_"); pat=[]
        for g in d["rates"]:
            base=BASE[g]
            if g=="encoder" and causal: base="causal_transformer"
            bd=dec.get((base,b,c))
            if not bd: pat=None; break
            r=bd["rates"]["all"]
            if g=="gdn": r/=3
            if g=="tcn" and "gdn" in name: r*=3
            pat.append(round(r,6))
        if pat is None: continue
        P=pts.get(cell,{}); ch=tuple(round(x,6) for x in d["rates"].values())
        key=next((k for k in P if all(abs(a/b-1)<0.01 for a,b in zip(k,pat))),None)
        gap=None
        if key:
            top=max(P,key=lambda k:P[k][0]); m,sd=P[top]; o=P[key][0]; gap=((m-o)/sd if sd else 0.0,m-o)
        rows2.append((ds,name.replace("causal_","c"),b,c,all(abs(a/b-1)<0.01 for a,b in zip(ch,pat)),None,gap))
print("ALL", summ(rows2))
for ds in ("cc25","tls_year22","quic22"): print(ds, summ([r for r in rows2 if r[0]==ds]))
for m in sorted(set(r[1] for r in rows2)): print(f"{m:18s}", summ([r for r in rows2 if r[1]==m and r[0]!="cc25"]))
for b in (10000,100000,1000000): print(b, summ([r for r in rows2 if r[2]==b and r[0]!="cc25"]))
print("\nbase models: 10M choice vs 1M choice (TLS/QUIC)")
for ds in ("tls_year22","quic22"):
    dec,_=load(ds)
    for (n,b,c),d in dec.items():
        if b==10000000: print(ds,n,c,"10M",d["rates"],"1M",dec.get((n,1000000,c),{}).get("rates"))
print("\nbase models: 1M choice / 100K choice ratio (TLS/QUIC)")
for ds in ("tls_year22","quic22"):
    dec,_=load(ds)
    print(ds, sorted(collections.Counter(round(dec[(n,1000000,c)]["rates"]["all"]/dec[(n,100000,c)]["rates"]["all"],2) for (n,b,c) in dec if b==1000000 and len(dec[(n,b,c)]["rates"])==1 and (n,100000,c) in dec).items()))
