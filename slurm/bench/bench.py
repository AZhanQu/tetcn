import importlib.util, sys, time, torch
spec=importlib.util.spec_from_file_location("t","/home/users/azq/tetcn/tetcn.py"); t=importlib.util.module_from_spec(spec); spec.loader.exec_module(t)
dev=sys.argv[1]; torch.set_num_threads(2)
specs=[s for s in t.context_sweep_specs() if s["seed"]==42 and s["data"]["design"]=="temporal"]
pick=[(v,c,j) for v in ["transformer","gdn","tcn"] for c,j in ([(240,4),(240,0),(60,4),(15,0)] if dev=="cuda" else [(60,4),(60,0),(15,4),(120,0)])]
for v,c,j in pick:
    s=next(x for x in specs if x["tags"]["variant"]==v and x["data"]["context"]==c and x["tags"]["target_parameters"]==t.sweep_targets(c)[j])
    if dev=="cpu" and not s["_cpu_ok"]: continue
    m=s["model"]; cfg=t.ModelConfig(**{**t._model_kwargs(m),"input_features":m.get("_input_features",20) if False else 20,"num_classes":7,"context":c})
    net=t.build_model(cfg).to(dev); opt=torch.optim.AdamW(net.parameters(),1e-3); mb=s["train"]["micro_batch"]
    x=torch.randn(128,c,20,device=dev); x[...,-1]=0; y=torch.randint(0,7,(128,),device=dev)
    def step():
        opt.zero_grad()
        for p in range(0,128,mb): torch.nn.functional.cross_entropy(net(x[p:p+mb]),y[p:p+mb]).backward()
        opt.step()
    step()
    if dev=="cuda": torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0=time.time(); n=3
    for _ in range(n): step()
    if dev=="cuda": torch.cuda.synchronize()
    st=(time.time()-t0)/n
    with torch.no_grad():
        t0=time.time(); net.eval(); net(x); 
        if dev=="cuda": torch.cuda.synchronize()
        ev=time.time()-t0; net.train()
    # epoch = 64 train steps + validation (~EPOCH_VAL_MAX windows / 128 forwards)
    ep=64*st+3500/128*ev
    mem=torch.cuda.max_memory_allocated()/2**30 if dev=="cuda" else 0
    print(f"{v:12s} ctx {c:3d} params {m['_parameters']:8d} micro {mb:3d} step {st:.3f}s epoch~{ep:.1f}s 60ep~{ep:.0f}min peakGB {mem:.1f} est {t.context_sweep_memory_gb(m,c,mb):.1f}",flush=True)
