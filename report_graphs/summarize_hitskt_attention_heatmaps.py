#!/usr/bin/env python3
"""Add paper-ready component observations from the already verified matrices."""
from pathlib import Path
import hashlib
import json
import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = Path(__file__).resolve().parent
    folder = root / 'attention_heatmaps'
    manifest_path = folder / 'reproducibility_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    for name, expected in manifest['files_sha256'].items():
        if digest(root / name) != expected:
            raise ValueError('Existing output hash mismatch: ' + name)
    observations, rows = [], []
    names = {'junyi':'Junyi','ednet_kt1':'EdNet-KT1','assist2012':'ASSIST2012'}
    for dataset in ('assist2012','junyi','ednet_kt1'):
        entry = manifest['datasets'].get(dataset, {})
        if entry.get('status') != 'verified':
            continue
        student = entry['students'][0]
        base = folder / dataset / 'student_01'
        components = {c['component']:c for c in student['components']}
        session = components['session_encoder']
        decoder = components['decoder']
        session_full = np.load(base / session['full_matrix'], allow_pickle=False).mean(0)
        last_session = len(session_full) - 2
        top_session = int(np.argmax(session_full[last_session]))
        eos_self = float(session_full[-1,-1])
        decoder_full = np.load(base / decoder['full_matrix'], allow_pickle=False).mean(0)
        query = decoder['displayed_positions_0_based'][-1]
        bos = float(decoder_full[query,0])
        displayed_mass = float(decoder_full[query,decoder['displayed_positions_0_based']].sum())
        text = (f"For {names[dataset]}, the last displayed Session Encoder query is historical session {last_session+1}; "
                f"its largest coefficient is {float(session_full[last_session,top_session]):.5f} on historical session {top_session+1}. "
                f"The terminal Session EOS query, retained in the full matrix, assigns weight {eos_self:.5f} to its own EOS key. "
                f"At the last displayed Decoder query, target-session exercise {query+1}, the full BOS-memory coefficient is {bos:.5f}, "
                f"and the displayed key subset retains total weight {displayed_mass:.5f}.")
        observations.append(text)
        rows.append(f"| {names[dataset]} | {last_session+1} | {top_session+1} | {eos_self:.5f} | {query+1} | {bos:.5f} | {displayed_mass:.5f} |")
    observed = ("# Observed component patterns\n\nThese values use the mean across trained heads for the representative student_01. "
        "Each quantity is recomputed from a verified full NPY, including special-token mass.\n\n"
        "| Dataset | Historical sessions | Peak key at last real Session query | Session EOS self-weight | Last displayed Decoder query | Full BOS coefficient | Displayed Decoder mass |\n"
        "|---|---:|---:|---:|---:|---:|---:|\n"+'\n'.join(rows)+'\n\n'+'\n\n'.join(observations)+
        "\n\nAction figures show the first 15 exercises of a completed session; their early diagonal and row sums reflect the permitted prefix. "
        "The Action EOS summary can attend to later exercises in that completed session, which are available before the target session. "
        "Session plots show real historical queries and omit the terminal EOS query; the full matrix records the actual summary-token weights. "
        "Correct/Padding and Decoder crops can omit different amounts of context, so their displayed color intensity and row mass cannot alone establish dataset differences. "
        "The paper subsection reports Action and Correct/Padding observations and includes the Session and Decoder observations above. "
        "These selected cases describe internal weighting, without establishing causal importance, population differences or actual mastery.\n")
    observed_path = folder / 'OBSERVED_PATTERNS.md'
    observed_path.write_text(observed, encoding='utf-8', newline='\n')
    paper_path = folder / 'PAPER_SUBSECTION.md'
    paper = paper_path.read_text(encoding='utf-8')
    begin, end = '<!-- component-observations -->', '<!-- /component-observations -->'
    if begin in paper:
        before, tail = paper.split(begin,1)
        _, after = tail.split(end,1)
        paper = before + after.lstrip('\n')
    paper = paper.replace('illustrative case studies','observational case studies')
    marker = 'Attention weights describe internal information weighting.'
    addition = begin+'\n'+'\n\n'.join(observations)+'\n'+end+'\n\n'
    paper = paper.replace(marker, addition+marker)
    paper_path.write_text(paper, encoding='utf-8', newline='\n')
    tex = paper.replace('# Attention Heatmaps',r'\subsection{Attention Heatmaps}')
    tex = tex.replace(begin,'').replace(end,'')
    tex_path = folder / 'paper_subsection.tex'
    tex_path.write_text(tex, encoding='utf-8', newline='\n')
    readme_path = folder / 'README.md'
    readme = readme_path.read_text(encoding='utf-8')
    sentence = ('\nThe paper is available as `PAPER_SUBSECTION.md` and `paper_subsection.tex`. '
        '`OBSERVED_PATTERNS.md` adds component statistics from the full matrices. Reproduce this editorial export with '
        '`python report_graphs/summarize_hitskt_attention_heatmaps.py` after running the generator.\n')
    if sentence not in readme:
        readme_path.write_text(readme+sentence, encoding='utf-8', newline='\n')
    for path in (Path(__file__),observed_path,paper_path,tex_path,readme_path):
        manifest['files_sha256'][path.relative_to(root).as_posix()] = digest(path)
    manifest['paper_component_summary_source_sha256'] = digest(Path(__file__))
    manifest_path.write_text(json.dumps(manifest,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
    print('Exported observed component statistics and paper subsection in Markdown and LaTeX.')


if __name__ == '__main__':
    main()
