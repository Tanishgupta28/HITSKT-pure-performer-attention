import os,json,csv,hashlib,collections
from pathlib import Path
r=Path(os.environ['R']);out=Path(os.environ['D'])
sizes=collections.Counter();groups=collections.defaultdict(list);seen=set()
for base in [Path.cwd(),r]:
 for p in base.rglob('*'):
  if not p.is_file() or p.is_symlink():continue
  st=p.stat()
  if (st.st_dev,st.st_ino) in seen:continue
  seen.add((st.st_dev,st.st_ino))
  sub=p.relative_to(base).parts
  if sub[0] in ['cla-width','linear-width'] or p.is_relative_to(out.resolve()):continue
  if '.git' in sub:k='Git'
  elif '__pycache__' in sub or '.pytest_cache' in sub:k='Caches'
  elif p.suffix in ('.tmp','.part','.link'):k='Temporary'
  elif sub[0]=='env':k='Environment'
  elif base==r and len(sub)==1 and p.suffix in ('.csv','.zip'):k='Raw'
  elif 'session_store' in sub:k='Timing' if p.name.startswith('timing') else 'Session stores'
  elif base==r and sub[0] in ('assist2012','ednet_kt1','junyi'):k='Processed other'
  elif p.suffix=='.pt':
   k=('Previous stage' if sub[0]=='cla-stage' else 'Historical')+(' resume' if 'last' in p.name else ' best')
   with p.open('rb') as f:groups[hashlib.file_digest(f,'sha256').hexdigest()].append(str(p))
  elif base==r or sub[0] in ('reports','experiments','report_graphs'):k='Outputs and logs'
  else:k='Other source'
  sizes[k]+=st.st_blocks*512
print(sizes, sum(sizes.values()))
print('duplicates',[v for v in groups.values() if len(v)>1])
rows=[dict(category=k,bytes=v,GiB=v/2**30) for k,v in sizes.items()]
(out/'storage.json').write_text(json.dumps(rows,indent=2))
(out/'previous-weights.json').write_text(json.dumps(groups,indent=2))
with (out/'storage.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
