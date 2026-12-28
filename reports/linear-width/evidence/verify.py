import json,os,hashlib,torch,optuna
from pathlib import Path
from scripts.tune_linear import DATASETS,profile,load_plan,import_full_runs,import_controls
from ktbench.models import HiTSKT
from scripts.train_baseline import _verify_finite_resume_state
w=Path(os.environ["W"])
out=Path(os.environ["D"])
rows=json.loads((out/'results/completed.json').read_text())
for d in DATASETS:
 cfg=profile(d,dict(dataset=d,seed=42,workers=2 if d=='assist2012' else 8))
 plan=load_plan(out/'optuna'/f'{d}.json',cfg)
 study=optuna.create_study(direction="maximize")
 import_controls(study,cfg,plan["grid"],None)
 fingerprint=hashlib.sha256((w.parent/d/'session_store/metadata.json').read_bytes()).hexdigest()
 import_full_runs(study,plan,cfg,fingerprint)
 n=len(study.trials)
 import_full_runs(study,plan,cfg,fingerprint)
 assert len(study.trials)==n==len(plan['completed_runs'])+2
 print(d,n,study.best_value)
with (out/'weights.sha256').open('w') as f:
 for row in rows:
  if row["status"]!='COMPLETE':continue
  folder=Path(row["source"])
  model=HiTSKT.from_checkpoint(folder/'best.pt')
  assert sum(p.numel() for p in model.parameters())==row['parameters']
  assert all(p.isfinite().all() for p in model.parameters())
  del model
  for file,key in [('best.pt','best_epoch'),('last.pt','epochs')]:
   path=folder/file
   state=torch.load(path,weights_only=True,map_location='cpu')
   assert state['epoch']==row[key] and state['experiment']==json.loads((folder/'config.json').read_text())
   if key=='epochs':
    _verify_finite_resume_state(state)
    assert len(state['history'])==row[key] and 'rng_state' in state
   else:assert state['validation_roc_auc']==row['best_validation_auc']
   del state
   with path.open('rb') as stream: print(hashlib.file_digest(stream,'sha256').hexdigest(),path,sep='  ',file=f)
print("Verified all 8 new best/last pairs")
