import sys; sys.argv=['x']; sys.path.insert(0,'/home/users/azq/tetcn')
import tetcn as T, numpy as np, time
t=time.time(); r=T.run_prepare(T.prepare_spec("cc25",30,anchors=True),None,4,print); print(r["store_info"], round(time.time()-t,1),"s")
s1=T.SplitData("cc25",30,"temporal",0,anchored=True); src=s1.source()
rows=np.arange(0,31554,997); g=src.gather(rows); print("x1 equal:", np.array_equal(g[...,:5], np.asarray(s1.pool.X[rows])), "flag sum", g[...,5].sum())
s81=T.SplitData("cc25",2430,"temporal",0,anchored=True); g81=s81.source().gather(rows)
print("x81 shape", g81.shape, "padded fraction", round(g81[...,5].mean(),3), "tail equal", np.array_equal(g81[:,-30:,:5], g[...,:5]))
s3=T.SplitData("cc25",10,"temporal",0,anchored=True); g3=s3.source().gather(rows); print("x1/3 tail equal", np.array_equal(g3[...,:5], g[:,-10:,:5]))
m=T.full_model_dict({"variant":"tcn","tcn_width":32,"tcn_blocks":4},6,7,90); tr=T.train_settings("warmup_linear",{"all":1e-3}); tr["epochs"]=2
spec=T.fit_spec("cc25",90,"temporal",0,m,tr,42); spec["data"]["anchored"]=True
import os; os.environ["TETCN_RUNS"]
from pathlib import Path
out=Path('/scratch/users/azq/tetcn_runs/tmp_anchor_fit'); out.mkdir(exist_ok=True)
import torch; res=T.fit_and_evaluate(spec,out,torch.device("cpu"),print); print("fit ok", res["input_features"], res["evaluations"]["val"]["windows"], round(res["evaluations"]["val"]["metrics"]["capture_balanced_macro_f1"],3))
