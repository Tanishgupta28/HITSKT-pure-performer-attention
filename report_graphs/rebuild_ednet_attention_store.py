#!/usr/bin/env python3
"""Lossless EdNet session-store reconstruction from the official full archives.

Uses the repository's exact question/skill mappings, sorted student members,
10-hour session rule, unanswered-row filter and chronological splits. Arrow
parses CSVs without computing unrelated descriptive audit tables. ALL eleven
historical store fingerprints must match before a completion marker is written.
Auxiliary elapsed/bundle arrays preserve the same source-row order for attention
availability checks. This script never writes model or experiment artifacts.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def read_student(archive, member, lookup, retained_only=False):
    raw = archive.read(member)
    if retained_only:
        # The immutable accepted source is audited as monotonic within each
        # file. Five sessions require at least four 10-hour separating gaps.
        # A shorter first-to-last span cannot contribute to the session store.
        # All eleven historical fingerprints still gate acceptance afterwards.
        first_start = raw.find(b'\n') + 1
        first_end = raw.find(b',', first_start)
        stripped = raw.rstrip(b'\r\n')
        last_start = stripped.rfind(b'\n') + 1
        last_end = stripped.find(b',', last_start)
        if first_end < 0 or last_end < 0:
            raise ValueError('Malformed immutable source student file')
        if int(stripped[last_start:last_end]) - int(raw[first_start:first_end]) < 4 * 36_000_000:
            return None
    table = pacsv.read_csv(pa.BufferReader(raw), read_options=pacsv.ReadOptions(use_threads=False),
        convert_options=pacsv.ConvertOptions(column_types={
            'timestamp': pa.int64(), 'solving_id': pa.int64(), 'question_id': pa.string(),
            'user_answer': pa.string(), 'elapsed_time': pa.int64()}, strings_can_be_null=False))
    if tuple(table.column_names) != ('timestamp', 'solving_id', 'question_id', 'user_answer', 'elapsed_time'):
        raise ValueError('Unexpected EdNet source columns')
    timestamp = table['timestamp'].to_numpy()
    solving = table['solving_id'].to_numpy()
    elapsed = table['elapsed_time'].to_numpy()
    question_number = pc.cast(pc.utf8_slice_codeunits(table['question_id'], 1), pa.int32()).to_numpy()
    answers = np.asarray(table['user_answer'].to_numpy(), dtype='S1')
    if (timestamp < 0).any() or (solving < 1).any() or (elapsed < 0).any() or not np.isin(answers, [b'', b'a', b'b', b'c', b'd']).all():
        raise ValueError('Invalid source field')
    if (question_number < 0).any() or (question_number >= len(lookup)).any() or (lookup[question_number, 0] == 0).any():
        raise ValueError('Unmapped question')
    order = np.argsort(timestamp, kind='stable') if np.any(np.diff(timestamp) < 0) else np.arange(len(timestamp))
    order = order[answers[order] != b'']
    q = question_number[order]
    mapped = lookup[q]
    return {'timestamp': timestamp[order], 'question_id': mapped[:, 0].astype('int32'),
            'skill_id': mapped[:, 1].astype('int32'),
            'correct': (answers[order].view('uint8') == mapped[:, 2]).astype('uint8'),
            'elapsed_time': elapsed[order], 'solving_id': solving[order]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo-root', type=Path, required=True)
    p.add_argument('--kt1-zip', type=Path, required=True)
    p.add_argument('--contents-zip', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--check-samples', type=int, default=0, help='Compare genuine source students with original parser, then exit')
    a = p.parse_args()
    sys.path.insert(0, str(a.repo_root.resolve()))
    from ktbench.data.ednet import load_question_metadata, build_metadata_mappings, sorted_student_members, assign_sessions_and_splits, _read_student
    from ktbench.data.session_store import SessionStoreMetadata
    historical = json.loads((a.repo_root / 'report_graphs/knowledge_state_heatmaps/reproducibility_manifest.json').read_text())['datasets']['ednet_kt1']['dataset_provenance']
    if digest(a.kt1_zip) != '0d13933f90201c5101c7fe8659e44474fa049e3fb93181a8ba6fb3e63267b535':
        raise ValueError('Official KT1 source hash mismatch')
    if digest(a.contents_zip) != 'aa910a0436d9dbac0ba232f55e27b37ad8d39da285fcf15f1c1eb5d064be98e7':
        raise ValueError('Official contents source hash mismatch')
    mappings = build_metadata_mappings(load_question_metadata(a.contents_zip))
    questions = mappings.questions
    numeric = [int(q[1:]) for q in questions.question_key]
    lookup = np.zeros((max(numeric) + 1, 3), dtype='int32')
    original_lookup = {}
    for row in questions.itertuples(index=False):
        lookup[int(row.question_key[1:])] = [row.question_id, row.skill_id, ord(row.correct_answer)]
        original_lookup[row.question_key] = (int(row.question_id), int(row.skill_id), row.correct_answer, bool(row.is_multitag), bool(row.is_untagged))
    started = time.monotonic()
    with ZipFile(a.kt1_zip) as archive:
        members = sorted_student_members(archive)
        if a.check_samples:
            picks = np.unique(np.linspace(0, len(members) - 1, a.check_samples, dtype=int))
            for i in picks:
                user, name = members[i]
                quick = read_student(archive, name, lookup)
                original, _, _ = _read_student(archive, name, user, original_lookup)
                for key, values in quick.items():
                    if not np.array_equal(values, np.asarray(original[key])):
                        raise ValueError('Original parser comparison failed: ' + key)
            print(json.dumps({'genuine_original_parser_comparisons': len(picks), 'all_six_fields_exact': True,
                              'seconds': time.monotonic() - started}), flush=True)
            return
        if a.output.exists():
            raise FileExistsError(a.output)
        a.output.mkdir(parents=True)
        meta = historical['session_store']
        shapes = {'question': ('int32', meta['interactions']), 'skill': ('int32', meta['interactions']),
                  'correct': ('uint8', meta['interactions']), 'timestamp_ms': ('int64', meta['interactions']),
                  'session_offsets': ('int64', meta['sessions'] + 1), 'session_student': ('int32', meta['sessions']),
                  'session_number': ('int32', meta['sessions']), 'session_split': ('uint8', meta['sessions']),
                  'student_offsets': ('int64', meta['students'] + 1),
                  'timing_elapsed_time': ('int64', meta['interactions']), 'timing_solving_id': ('int64', meta['interactions'])}
        arrays = {k: np.lib.format.open_memmap(a.output / (k + '.npy'), mode='w+', dtype=d, shape=(n,))
                  for k, (d, n) in shapes.items()}
        e = s = u = maximum = 0
        split_counts = np.zeros(3, dtype='int64')
        for index, (_, member) in enumerate(members, 1):
            values = read_student(archive, member, lookup, retained_only=True)
            if values is None:
                if index % 10000 == 0:
                    print(f'processed {index:,}/{len(members):,}; retained {u:,}; events {e:,}; seconds {time.monotonic()-started:.1f}', flush=True)
                continue
            if len(values['timestamp']):
                session_ids, splits, count = assign_sessions_and_splits(values['timestamp'].tolist())
            else:
                session_ids, splits, count = np.empty(0, dtype='int32'), np.empty(0, dtype='uint8'), 0
            if count >= 5:
                length = len(values['timestamp'])
                if e + length > meta['interactions'] or s + count > meta['sessions'] or u >= meta['students']:
                    raise ValueError('Historical store dimensions exceeded')
                starts = np.r_[0, np.flatnonzero(np.diff(session_ids)) + 1]
                maximum = max(maximum, int(np.diff(np.r_[starts, length]).max()))
                for output, key in [('question','question_id'), ('skill','skill_id'), ('correct','correct'),
                                    ('timestamp_ms','timestamp'), ('timing_elapsed_time','elapsed_time'), ('timing_solving_id','solving_id')]:
                    arrays[output][e:e + length] = values[key]
                arrays['student_offsets'][u] = s
                arrays['session_offsets'][s:s + count] = starts + e
                arrays['session_student'][s:s + count] = u + 1
                arrays['session_number'][s:s + count] = np.arange(1, count + 1)
                arrays['session_split'][s:s + count] = splits[starts]
                split_counts += np.bincount(splits[starts], minlength=3)
                e += length
                s += count
                u += 1
            if index % 10000 == 0:
                print(f'processed {index:,}/{len(members):,}; retained {u:,}; events {e:,}; seconds {time.monotonic()-started:.1f}', flush=True)
        arrays['student_offsets'][u] = s
        arrays['session_offsets'][s] = e
        for array in arrays.values():
            array.flush()
        if (e, s, u, maximum) != (meta['interactions'], meta['sessions'], meta['students'], meta['maximum_session_length']):
            raise ValueError('Historical dataset dimensions do not match')
        metadata = asdict(SessionStoreMetadata(format_version=2, interactions=e, sessions=s, students=u,
            num_questions=meta['num_questions'], num_skills=meta['num_skills'], maximum_session_length=maximum,
            split_sessions=dict(zip(('train','validation','test'), split_counts.tolist()))))
        (a.output / 'metadata.json').write_text(json.dumps(metadata, indent=2, sort_keys=True)+'\n', encoding='utf-8', newline='\n')
        (a.output / '_SUCCESS').write_bytes(b'complete\n')
        hashes = {name: digest(a.output / name) for name in historical['files_sha256']}
        if hashes != historical['files_sha256']:
            (a.output / '_SUCCESS').unlink()
            raise ValueError('Rebuilt store fingerprint mismatch: '+str([k for k in hashes if hashes[k]!=historical['files_sha256'][k]]))
        timing = {'format_version':1, 'source_kt1_sha256':digest(a.kt1_zip), 'source_contents_sha256':digest(a.contents_zip),
                  'all_eleven_historical_store_files_exact':True,
                  'files_sha256':{k: digest(a.output/k) for k in ('timing_elapsed_time.npy','timing_solving_id.npy')},
                  'source_script_sha256':digest(Path(__file__)), 'seconds':time.monotonic()-started}
        (a.output / 'timing_provenance.json').write_text(json.dumps(timing, indent=2)+'\n', encoding='utf-8', newline='\n')
        print(json.dumps(timing, indent=2), flush=True)


if __name__ == '__main__':
    main()
