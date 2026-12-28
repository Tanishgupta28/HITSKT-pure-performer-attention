import os,sys,json,hashlib,numpy as np
from pathlib import Path
from ktbench.data.session_store import SessionStore,RollingSessionDataset
from ktbench.data.algebra2005 import AlgebraSessionTargets
d=sys.argv[1]
r=Path(os.environ['R'])/d/'session_store'
a=Path('report_graphs/ablation/evidence')/d/'no_dropout'
e=json.loads((a/'dataset_verification.json').read_text())
b=Path('experiments/hitskt')/d/'full'
stats=json.loads((b/'dataset_stats.json').read_text())
base=json.loads((b/'config.json').read_text())
abl=json.loads((a/'config.json').read_text())
for k in ['heads','width','feedforward_width','learning_rate','epoch_ceiling','seed','maximum_batch_size','token_budget','bucket_size','optimizer','weight_decay','history_sessions','early_stopping_patience','early_stopping_min_delta','action_layers','decoder_layers','correct_layers','session_layers']:
 assert base[k]==abl[k], k
assert abl['dropout']==0 and base['dropout']==.1
print('comparable no_dropout',d)
errors=[]
for key,ref in e['session_store_files_sha256'].items():
 with (r/key).open('rb') as f: h=hashlib.file_digest(f,'sha256').hexdigest()
 if ref!=h: errors.append((key,h))
print('store differences',errors)
s=SessionStore(r)
for k in ['students','sessions','interactions']:
 assert s.metadata[k]==stats[k]
for k in ['questions','skills']: assert s.metadata['num_'+k]==stats[k]
assert s.strict_timestamp_history==e['strict_timestamp_history']
for split,expected in e['splits'].items():
 ds=(AlgebraSessionTargets if s.strict_timestamp_history else RollingSessionDataset)(s,split,history_sessions=15)
 assert len(ds)==expected['target_examples']
 ids=ds.targets
 digest=hashlib.sha256()
 n=0
 for i in range(0,len(ids),20000):
  j=ids[i:i+20000]
  starts=s.session_offsets[j]
  lens=s.session_offsets[j+1]-starts
  events=np.arange(lens.sum())+np.repeat(starts-(lens.cumsum()-lens),lens)
  digest.update(events.astype('<i8').tobytes())
  n+=len(events)
 print(split,n,digest.hexdigest(),expected['ordered_event_id_sha256']==digest.hexdigest())
 assert n==stats['target_counts'][split]==expected['targets']
 assert digest.hexdigest()==expected['ordered_event_id_sha256']
assert not errors
print('PASS')
