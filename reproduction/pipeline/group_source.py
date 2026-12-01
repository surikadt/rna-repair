"""Lossless full-pool >=90% edit-identity grouping before final dataset splits.

For distance <=e, at least one of e+1 disjoint source segments is untouched.
Its first seven bases must occur in the other sequence. Every candidate is
verified by exact Levenshtein distance. No mutation or repair label is read.
Legacy cross-split connected components are quarantined, never reassigned.
"""
import collections
import math
import time
from array import array
from rapidfuzz.distance import Levenshtein
import csv
import json
from pathlib import Path

from inventory import UnionFind

ROOT = Path(__file__).resolve().parent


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

def candidate_fragments(seq):
    maximum_peer = min(150,math.floor(len(seq)/.9+1e-8))
    errors = math.floor(.1*maximum_peer+1e-8)
    parts = errors+1
    return {seq[math.floor(t*len(seq)/parts):math.floor(t*len(seq)/parts)+7] for t in range(parts)}

def main():
    start = time.perf_counter()
    rows = [r for r in read(ROOT/'source_pool.csv') if r['prediction_usable']=='1']
    uf = UnionFind({r['family_group'] for r in rows})
    inverted = collections.defaultdict(lambda:array('I'))
    for index,row in enumerate(rows):
        seq = row['sequence']
        for gram in {seq[i:i+7] for i in range(len(seq)-6)}:
            inverted[gram].append(index)
    checks,edges = 0,[]
    for index,row in enumerate(rows):
        seq = row['sequence']
        candidates = set()
        for gram in candidate_fragments(seq):
            candidates.update(inverted.get(gram,()))
        for j in candidates:
            if j<=index:
                continue
            other = rows[j]
            if row['family_group']==other['family_group'] or uf.find(row['family_group'])==uf.find(other['family_group']):
                continue
            cutoff = math.floor(.1*max(len(seq),len(other['sequence']))+1e-8)
            if abs(len(seq)-len(other['sequence']))>cutoff:
                continue
            checks += 1
            if Levenshtein.distance(seq,other['sequence'],score_cutoff=cutoff)<=cutoff:
                uf.union(row['family_group'],other['family_group'])
                edges.append({'left_sequence':row['sequence_id'],'right_sequence':other['sequence_id'],
                    'left_component':row['family_group'],'right_component':other['family_group']})
        if index%5000==0:
            print('Full grouping',index,'/',len(rows),'checks',checks,'joins',len(edges),flush=True)
    source_split = collections.defaultdict(set)
    members = collections.defaultdict(set)
    for row in rows:
        group = uf.find(row['family_group'])
        source_split[group].add(row['provisional_split'])
        members[group].add(row['family_group'])
    known_blocked = set(json.loads((ROOT/'quarantined_components.json').read_text()))
    quarantined = {group for group,splits in source_split.items() if len(splits)>1 or members[group]&known_blocked}
    mapping = []
    for original in sorted(uf.parent):
        group = uf.find(original)
        mapping.append({'source_component':original,'full_component':group,
           'split':'quarantine' if group in quarantined else next(iter(source_split[group])),
           'legacy_splits':';'.join(sorted(source_split[group]))})
    lookup = {r['source_component']:r for r in mapping}
    complete = [{**r,'source_component':r['family_group'],'family_group':lookup[r['family_group']]['full_component'],
                'provisional_split':lookup[r['family_group']]['split']} for r in rows]
    write('full_component_map.csv',mapping)
    write('complete_source_pool.csv',complete)
    write('full_similarity_component_joins.csv',edges)
    dump('full_grouping_cost.json',{'originals':len(rows),'exact_cross_component_comparisons':checks,'new_component_joins':len(edges),
       'components':len(members),'quarantined_connected_components':len(quarantined),
       'split_originals':dict(collections.Counter(r['provisional_split'] for r in complete)),
       'wall_seconds':time.perf_counter()-start,'algorithm':'lossless disjoint-segment seven-mer candidate index + exact normalized Levenshtein >=90%',
       'mutation_or_repair_outcomes_used':False,'quarantine_policy':'preserve legacy reservations; quarantine entire connected components spanning legacy splits or previously blocked components'})

if __name__=='__main__':
    main()
