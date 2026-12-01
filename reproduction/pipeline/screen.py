"""Recreate the historical development screen and its component quarantine."""
import argparse
import collections
import csv
import hashlib
import itertools
import json
import math
import os
import platform
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path

import RNA
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT/'config.json').read_text())['screen']
(ROOT/'.cache').mkdir(exist_ok=True)
os.environ['TMPDIR'] = str(ROOT/'.cache')
import inventory as old
os.environ['TMPDIR'] = str(ROOT/'.cache')
old.CFG.update(seed=CFG['seed'],mutations_per_sequence=CFG['damage_draws_per_original'],
               one_edit_seconds_limit=600,one_edit_predicted_seconds_gate=1e12)

def read_csv(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))

def write_csv(name,rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (ROOT/name).open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def dump(name,value):
    (ROOT/name).write_text(json.dumps(value,indent=2))

def construct():
    start = time.perf_counter()
    records = [r for r in read_csv(ROOT/'sequences.csv')
               if r['acgu_only']=='1' and 50<=int(r['length'])<=150]
    prior_map = {r['inventory_group']:r for r in read_csv(ROOT/'split_component_map.csv')}
    for r in records:
        if r['family_group'] in prior_map:
            mapped = prior_map[r['family_group']]
            r['family_group'],r['provisional_split'] = mapped['benchmark_group'],mapped['split']
    pool = [r for r in records if r['provisional_split']==CFG['development_split']]
    reserved = [r for r in records if r['provisional_split']!=CFG['development_split']]
    rng = random.Random(CFG['seed'])
    rng.shuffle(pool)
    pool = pool[:CFG['maximum_screened_originals']]
    attempts = read_csv(ROOT/'sampling_log.csv') if (ROOT/'sampling_log.csv').exists() else []
    targets = read_csv(ROOT/'sampling_predictions.csv') if (ROOT/'sampling_predictions.csv').exists() else []
    rejections = read_csv(ROOT/'metadata_guard_rejections.csv') if (ROOT/'metadata_guard_rejections.csv').exists() else []
    blocked = {r['family_group'] for r in rejections}
    hard = []
    for r in attempts:
        r.pop('cohort_index',None)
    for r in sorted(attempts,key=lambda r:int(r['sampling_index'])):
        if r['category']=='C' and int(r['trial'])==CFG['hard_selection_trial'] and r['family_group'] not in blocked and len(hard)<CFG['target_hard_originals']:
            r['cohort_index'] = len(hard)
            hard.append(r)
    checked,near_edges = 0,0
    batch_costs = read_csv(ROOT/'construction_batches.csv') if (ROOT/'construction_batches.csv').exists() else []
    prior_seconds = sum(float(r['batch_wall_seconds']) for r in batch_costs)
    resume_offset = max((int(r['offset'])+CFG['sampling_batch_originals'] for r in batch_costs),default=0)
    with ProcessPoolExecutor(max_workers=CFG['workers']) as executor:
        for offset in range(resume_offset,len(pool),CFG['sampling_batch_originals']):
            if len(hard)>=CFG['target_hard_originals']:
                break
            batch_start = time.perf_counter()
            selected = []
            for idx,r in enumerate(pool[offset:offset+CFG['sampling_batch_originals']],offset):
                if r['family_group'] in blocked:
                    continue
                # Sequence-only guard against near identity to reserved components.
                seq = r['sequence']
                rejected = None
                for other in reserved:
                    maximum = max(len(seq),len(other['sequence']))
                    cutoff = math.floor(.1*maximum+1e-8)
                    if abs(len(seq)-len(other['sequence']))>cutoff:
                        continue
                    checked += 1
                    if Levenshtein.distance(seq,other['sequence'],score_cutoff=cutoff)<=cutoff:
                        rejected = other
                        near_edges += 1
                        break
                if rejected:
                    blocked.add(r['family_group'])
                    rejections.append({'sequence_id':r['sequence_id'],'family_group':r['family_group'],
                       'reserved_sequence_id':rejected['sequence_id'],'reserved_component':rejected['family_group'],
                       'reason':'>=90% normalized Levenshtein identity to a reserved component','sampling_index':idx})
                    continue
                rec = dict(r,draw_id=idx,sampling_index=idx)
                selected.append(rec)
            selected = [r for r in selected if r['family_group'] not in blocked]
            futures = {executor.submit(old.process_sequence,(r,'uniform',len(selected)/max(1,len(pool)))):r for r in selected}
            completed = []
            for future in as_completed(futures):
                rec = futures[future]
                rows,target = future.result()
                for row in rows:
                    row['instance_id'] = f"uniform:{rec['sequence_id']}:{row['trial']}:draw{rec['draw_id']}"
                    row['sampling_index'] = rec['sampling_index']
                    row['sequence_probability_kind'] = 'uniform random-permutation prefix conditional on metadata guard'
                    row['sequence_selection_probability'] = ''
                completed.append((rec,rows,target))
            # Only a deterministic prefix, never fastest worker completion, selects the cohort.
            for rec,rows,target in sorted(completed,key=lambda x:x[0]['sampling_index']):
                attempts.extend(rows)
                targets.append(target)
                cc = [r for r in rows if r['category']=='C' and r['trial']==CFG['hard_selection_trial']]
            hard = []
            for row in sorted(attempts,key=lambda r:int(r['sampling_index'])):
                row.pop('cohort_index',None)
                row['development_eligible_after_guard'] = int(row['family_group'] not in blocked)
                if row['category']=='C' and int(row['trial'])==CFG['hard_selection_trial'] and row['family_group'] not in blocked and len(hard)<CFG['target_hard_originals']:
                    row['cohort_index'] = len(hard)
                    hard.append(row)
            batch_costs.append({'offset':offset,'originals_labeled':len(selected),'batch_wall_seconds':time.perf_counter()-batch_start,
                                'hard_originals_accumulated':len(hard)})
            write_csv('sampling_log.csv',attempts)
            write_csv('sampling_predictions.csv',targets)
            write_csv('metadata_guard_rejections.csv',rejections)
            write_csv('hard_cohort.csv',hard)
            write_csv('construction_batches.csv',batch_costs)
            print(f'Construction: {len(targets)} originals, {len(attempts)} damage draws, {len(hard)} distinct C originals; {time.perf_counter()-start:.1f}s',flush=True)
            if len(hard)>=CFG['target_hard_originals']:
                break
    for row in attempts:
        row['development_eligible_after_guard'] = int(row['family_group'] not in blocked)
    write_csv('sampling_log.csv',attempts)
    write_csv('hard_cohort.csv',hard)
    dump('quarantined_components.json',sorted(blocked))
    dump('construction_cost.json',{'wall_seconds':time.perf_counter()-start,'workers':CFG['workers'],
          'originals_labeled':len(targets),'attempts':len(attempts),'hard_originals':len(hard),
          'physical_folds':sum(int(r['total_folds']) for r in targets),'cache_hits':sum(int(r['cache_hits']) for r in targets),
          'summed_fold_elapsed_seconds':sum(float(r['fold_seconds']) for r in targets),'new_guard_comparisons':checked,
          'guard_rejections':len(rejections),'quarantined_components':len(blocked),'new_near_reserved_edges':near_edges,
          'eligible_training_originals_before_guard':sum(r['provisional_split']=='train' for r in records),
          'reserved_originals_never_folded_or_labeled':len(reserved),
          'previous_completed_batch_wall_seconds':prior_seconds,
          'total_completed_batch_wall_seconds':sum(float(r['batch_wall_seconds']) for r in batch_costs),
          'sampling_law':'Uniform seeded permutation of original strings; two IID uniform position/base damage draws; only preassigned trial 0 eligible for hard selection; metadata-only near-identity quarantine; first 500 trial-0 C originals in sampling order',
          'source_sha256':hashlib.sha256((ROOT.parent/'data/rfam-official/seed_sequences.csv').read_bytes()).hexdigest()})


if __name__ == "__main__":
    assert RNA.__version__ == CFG["viennarna"]
    construct()
