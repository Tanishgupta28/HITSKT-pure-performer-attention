"""Render and verify the frozen 14:59 UTC table in a fresh output directory."""
from scripts import hyperparameter_tuning as h
from pathlib import Path
from collections import Counter
import os, json, tempfile, subprocess, shutil, zipfile, math
from PIL import Image, ImageOps
from xml.etree import ElementTree as ET

W=Path(os.environ['W'])

out=Path(os.environ["TABLE_OUTPUT"]).resolve()
out.mkdir(exist_ok=False, parents=True)
name='optuna_only_tuning'
h.TITLE='HiTSKT with Causal Linear Attention — Optuna-only tuning trials'
report=h.JOINT/'ednet-extension/report.txt'
stamp=report.read_text().splitlines()[0].split(' | ')[-1]
snapshot=h.datetime.strptime(stamp,"%Y-%m-%d %H:%M:%S UTC")
assert stamp == '2026-12-28 14:59:01 UTC'
groups=[]
for d,dataset in h.DATASETS.items():
    trials=h.load(h.JOINT/('ednet-extension/trials.json' if d=='ednet_kt1' else f'final/{d}.json'))
    heads=h.load(Path('reports/research-release/contracts')/(d+'.json'))['config']['heads']
    h.verify(W/d,trials,heads)
    attempts={}
    for r in trials:
        if r['origin']!='joint' or r.get('duplicate_of') is not None or r['status']=='WAITING':
            continue
        assert r['dataset']==d and r['best_validation_auc'] is not None
        key=r['resume_id'] if r['resume_id'] is not None else r['trial']
        if key in attempts:
            pred=attempts[key]
            assert pred['status']=='INTERRUPTED'
            assert all(pred[k]==r[k] for k in h.PARAMS)
            assert r['best_validation_auc']>=pred['best_validation_auc']
        attempts[key]=r
    rows=list(attempts.values())
    assert len(rows)==len(set(tuple(r[k] for k in h.PARAMS) for r in rows))
    assert len(rows)==(14 if d=='ednet_kt1' else 20)
    best=max((r for r in rows if r['status']=='COMPLETE'),key=lambda r:r['best_validation_auc'])
    group=[]
    for r in rows:
        highlight=r is best
        status=r['status'].title()
        if highlight:
            status='Provisional best' if d=='ednet_kt1' else 'Complete (best)'
        elif r['resume_id'] is not None:
            status='Complete (resumed)'
        elif r['status']=='RUNNING':
            status=f"Running ({r['epochs']} epochs)"
        group.append(((dataset,r['trial'],r['learning_rate'],r['width'],heads,r['dropout'],r['maximum_batch_size'],r['best_validation_auc'],'Optuna',status),highlight))
    groups.append(group)
    print(dataset, len(group),Counter(r['status'] for r in rows), 'best',best['trial'],best['objective'])
assert report.read_text().splitlines()[0].endswith(stamp)
notes=[
    f"Snapshot on {snapshot:%d %B %Y at %H:%M UTC}. Bold rows mark the highest validation ROC-AUC among completed Optuna trials. The EdNet-KT1 study is paused. Its leader is provisional.",
    "Trial numbers retain their original study IDs. EdNet-KT1 trial 6 includes the work from interrupted trial 5. Trial 18 is queued to resume trial 17.",
    "Pruned and interrupted trials show their highest recorded validation scores and are ineligible for selection."
]
with tempfile.TemporaryDirectory() as temp:
    p=Path(temp)
    h.workbook(p/(name+'.xlsx'),groups,notes)
    for stem,continuous in [(name,False),('continuous',True)]:
        source=h.latex(groups,notes,continuous).replace('tab:hitskt-tuning','tab:hitskt-optuna-only').replace(' — ',' --- ').replace(r'\arraystretch}{1.17}',r'\arraystretch}{1.58}').replace(r'\textbf{HiTSKT',r'\large\textbf{HiTSKT')
        (p/(stem+'.tex')).write_text(source)
        h.compile_table(p,stem)
    subprocess.run(['pdftoppm','-singlefile','-r','360','-gray','continuous.pdf','page'],cwd=p,check=True)
    with Image.open(p/'page.pgm') as im:
        canvas=ImageOps.expand(im.crop(ImageOps.invert(im).getbbox()),border=80,fill=255)
        canvas.save(p/(name+'.png'),dpi=(360,360))
    rows=sum(groups,[])
    assert len(rows)==54
    assert [r[1] for r,b in rows if b]==[27,21,12]
    for g,ids in zip(groups,[range(9,29),range(5,25),[3,4,*range(6,18)]],strict=True):
        assert [r[1] for r,b in g]==list(ids)
        assert all(r[8]=='Optuna' for r,b in g)
    with zipfile.ZipFile(p/(name+'.xlsx')) as z:
        assert z.testzip() is None
        def tree(part):return ET.fromstring(z.read('xl/'+part))
        texts=[''.join(v.itertext()) for v in tree('sharedStrings.xml')]
        sty=tree('styles.xml')
        formats=sty.find('{*}cellXfs')
        fonts=sty.find('{*}fonts')
        cells=tree('worksheets/sheet1.xml').find('{*}sheetData')
        for row,(values,bold) in zip(cells,[([t.replace('\n',' ') for t in h.HEADERS],True)]+rows,strict=True):
            for cell,target in zip(row,values,strict=True):
                fmt=formats[int(cell.attrib['s'])]
                font=fonts[int(fmt.get('fontId'))]
                assert (font.find('{*}b') is not None)==bold
                assert font.find('{*}name').get('val')=='Times New Roman'
                assert int(fmt.get('borderId'))>0
                value=cell.find('{*}v').text
                if cell.get('t')=='s':assert texts[int(value)]==target
                else:assert math.isclose(float(value),target,rel_tol=2e-15)
    tex=(p/(name+'.tex')).read_text()
    for group in groups:
        for row,bold in group:
            parts=h.display(row)
            if bold:parts=[r'\textbf{'+v+'}' for v in parts]
            assert tex.count(' & '.join(parts)+r' \\ \hline')==1
    for stem in [name,'continuous']:
        text=subprocess.check_output(['pdftotext','-layout',str(p/(stem+'.pdf')),'-'],text=True)
        pages=text.rstrip('\f\n').split('\f')
        assert len(pages)==(1 if stem=='continuous' else 3)
        assert 'Imported' not in text and 'Pilot' not in text
        for group in groups:
            data=[' '.join(line.split()) for line in text.splitlines() if line.lstrip().startswith(group[0][0][0]+' ')]
            assert data==[' '.join(h.display(row)) for row,_ in group], (stem,data[:1],len(data))
    with Image.open(p/(name+'.png')) as im:
        assert im.mode=='L' and im.info['dpi'][0]>359 and im.size==canvas.size
        assert im.tobytes()==canvas.tobytes()
        print('PNG',im.size,im.info['dpi'])
        im.thumbnail((830,1280))
        im.save(p/'optuna-proof.png')
    subprocess.run(['pdftoppm','-f','3','-l','3','-scale-to','960','-singlefile','-png',str(p/(name+'.pdf')),str(p/'optuna-p3')],check=True)
    for ext in ['png','pdf','tex','xlsx']:
        src=p/(name+'.'+ext)
        dest=out/src.name
        shutil.copyfile(src,dest)
        assert src.read_bytes()==dest.read_bytes()
        print(dest,dest.stat().st_size)
print("Verified all 540 trial fields and bold formatting across three winning rows.")
