"""Predict target MFE structures for the complete eligible source pool."""

import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import inventory as old

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / 'config.json').read_text())['screen']


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write(name, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (ROOT / name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def dump(name, value):
    (ROOT / name).write_text(json.dumps(value, indent=2))

def original_prediction(row):
    try:
        db,e = old.fold(row['sequence'])
        return {**row,'target_structure':db,'target_energy':e,'prediction_usable':1}
    except Exception as error:
        return {**row,'prediction_usable':0,'prediction_error':repr(error)}

def inventory():
    start = time.perf_counter()
    rows = [r for r in read(ROOT/'sequences.csv') if r['acgu_only']=='1' and 50<=int(r['length'])<=150]
    mappings = {r['inventory_group']:r for r in read(ROOT/'split_component_map.csv')}
    for row in rows:
        if row['family_group'] in mappings:
            m = mappings[row['family_group']]
            row['family_group'],row['provisional_split'] = m['benchmark_group'],m['split']
    cached = {r['sequence_id']:r for r in read(ROOT/'sampling_predictions.csv') if r['prediction_usable']=='1'}
    done,pending = [],[]
    for row in rows:
        if row['sequence_id'] in cached:
            hit = cached[row['sequence_id']]
            done.append({**row,'target_structure':hit['target_structure'],'target_energy':float(hit['target_energy']),'prediction_usable':1})
        else:
            pending.append(row)
    with ProcessPoolExecutor(max_workers=CFG['workers']) as pool:
        for index,result in enumerate(pool.map(original_prediction,pending,chunksize=64),1):
            done.append(result)
            if index%5000==0:
                print('Inventory',index,'/',len(pending),flush=True)
    write('source_pool.csv',sorted(done,key=lambda r:r['sequence_id']))
    dump('inventory_cost.json',{'candidate_originals':len(rows),'usable_originals':sum(r['prediction_usable'] for r in done),
      'new_target_folds':len(pending),'cached_target_folds':len(rows)-len(pending),'workers':CFG['workers'],
      'wall_seconds':time.perf_counter()-start,'reserved_data':'original input/target preprocessing only; no reserved damage or repair outcomes'})


if __name__ == "__main__":
    inventory()
