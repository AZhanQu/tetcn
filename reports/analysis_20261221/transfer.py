"""Dec 21: how well each dataset's chosen learning rates do on the other datasets (gap of the borrowed rate below the
target's best point, in the target's SD and in val F1). Points with 15 fits only."""
import json,statistics as st,collections,os,sys
DS=("cc25","tls_year22","quic22")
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
        if t.get("arm")!="network" or cell not in dec: continue
        p=f"trials/{r['id'][:2]}/{r['id']}/result.json"
        if not os.path.exists(p): continue
        x=json.load(open(p))
        v=x["result"]["evaluations"]["val"]["metrics"]["capture_balanced_macro_f1"] if x.get("status")=="ok" else -1.0
        raw[(cell,tuple(t["lr_exponents"]))].append(v)
    pts=collections.defaultdict(dict)
    for (cell,e),v in raw.items():
        if len(v)<15: continue
        start=dec[cell]["start"]; pts[cell][tuple(round(s*3**x,6) for s,x in zip(start.values(),e))]=(st.mean(v),st.pstdev(v))
    ch={cell:tuple(round(x,6) for x in d["rates"].values()) for cell,d in dec.items()}
    return ch,pts
L={ds:load(ds) for ds in DS}
rows=[]
for src in DS:
    for tgt in DS:
        if src==tgt: continue
        ch,_=L[src]; _,P=L[tgt]
        for cell,rate in ch.items():
            if cell not in P or not P[cell]: continue
            top=max(P[cell],key=lambda k:P[cell][k][0]); m,sd=P[cell][top]
            o=P[cell].get(rate)
            rows.append((src,tgt,cell,None if o is None else (m-o[0])/sd if sd else 0.0,None if o is None else m-o[0]))
json.dump([[a,b,list(c),d,e] for a,b,c,d,e in rows],open(os.path.expanduser("~/tetcn_stage_resume/hourly/transfer.json"),"w"))
def summ(sel):
    g=[r for r in sel if r[3] is not None]; n=len(sel)
    if not g: return f"n={n}"
    same=sum(1 for r in g if r[4]==0); tie=sum(1 for r in g if r[3]<=1)
    return f"settings {n:3d}, rate tried {len(g):3d}: exact best {same:3d}, within 1 SD {tie:3d} ({100*tie/len(g):.0f}%), median gap {st.median(r[3] for r in g):.2f} SD, mean F1 loss {st.mean(r[4] for r in g):.4f}, worst {max(r[4] for r in g):.4f}, not tried {n-len(g)}"
for src in DS:
    for tgt in DS:
        if src!=tgt: print(f"{src:10s} -> {tgt:10s}", summ([r for r in rows if r[0]==src and r[1]==tgt]))
print()
for src in DS:
    print(f"{src:10s} -> others    ", summ([r for r in rows if r[0]==src]))
print()
for b in (10000,100000,1000000,10000000):
    for src in DS:
        s=[r for r in rows if r[0]==src and r[2][1]==b]
        if s: print(b, f"{src:10s} -> others", summ(s))
