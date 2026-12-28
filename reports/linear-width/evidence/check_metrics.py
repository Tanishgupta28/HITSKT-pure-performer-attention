import json,os,math,subprocess
from pathlib import Path
d=Path(os.environ["D"])
data=json.loads(Path("reports/linear-stage/results/replays.json").read_text())
r=next(x for x in data if x['run']=='replay-junyi')
ref=json.loads(Path("experiments/hitskt/junyi/full/final_results.json").read_text())['test']
res={}
for k,x in [('historical',ref),('replay',r)]:
 n=x['targets']
 pos=1668733
 tp=round(pos*x['recall']);fn=pos-tp
 fp=round(tp/x['precision'])-tp;tn=n-pos-fp
 metrics=dict(accuracy=(tp+tn)/n,precision=tp/(tp+fp),recall=tp/pos,f1=2*tp/(2*tp+fp+fn))
 errors={q:metrics[q]-x[q] for q in metrics}
 assert all(abs(v)<1e-15 for v in errors.values())
 res[k]=dict(tp=tp,fn=fn,fp=fp,tn=tn,metrics=metrics,errors=errors)
for f in ['ktbench/config.py','ktbench/metrics.py','ktbench/models/hitskt.py','ktbench/models/performer.py']:
 assert subprocess.check_output(['git','show','d6c0ff4:'+f])==Path(f).read_bytes()
res['delta']={k:r[k]-ref[k] for k in ref}
print(res)
(d/'junyi-metrics.json').write_text(json.dumps(res,indent=2))
