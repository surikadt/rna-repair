"""Build the unique Rfam sequence inventory and provide the historical screen's fold logic."""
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
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import RNA
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parent
(ROOT/'.cache').mkdir(exist_ok=True)
os.environ['TMPDIR'] = str(ROOT/'.cache')
SOURCE = ROOT.parent/'data/rfam-official/seed_sequences.csv'
CFG = json.loads((ROOT/'config.json').read_text())['inventory']
BINS = [('50-100',50,100),('101-150',101,150),('151-200',151,200),('201-300',201,300),('301-500',301,500),('over-500',501,100000)]
RANGES = BINS+[('50-150',50,150),('50-200',50,200),('50-300',50,300),('50-500',50,500),('100-250',100,250),('150-300',150,300),('all',0,100000)]
CANON = {'AU','UA','CG','GC','GU','UG'}
BASES = 'ACGU'
CONTEXT = {'h':'hairpin','i':'internal_or_bulge','m':'multibranch','e':'external'}

def sid(seq):
    return hashlib.sha256(seq.encode()).hexdigest()[:20]

def write_csv(name, records):
    if not records:
        return
    keys = list(dict.fromkeys(k for r in records for k in r))
    with (ROOT/name).open('w',newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(records)

def read_csv(name):
    with (ROOT/name).open() as f:
        return list(csv.DictReader(f))

def pairs(db):
    stack, out = [],set()
    for i,c in enumerate(db):
        if c == '(':
            stack.append(i)
        elif c == ')':
            if not stack:
                raise ValueError('Invalid MFE structure')
            out.add((stack.pop(),i))
        elif c != '.':
            raise ValueError('Invalid MFE character')
    if stack:
        raise ValueError('Unbalanced MFE structure')
    return out

def fold(seq):
    md = RNA.md()
    md.temperature = CFG['temperature_C']
    md.dangles = CFG['dangles']
    db,energy = RNA.fold_compound(seq,md,RNA.OPTION_MFE).mfe()
    if len(db) != len(seq) or not math.isfinite(energy) or energy >= 100000:
        raise ValueError('Unusable RNAfold prediction')
    pairs(db)
    return db,float(energy)

def contexts(db):
    ps = pairs(db)
    partner = {i:j for a,b in ps for i,j in [(a,b),(b,a)]}
    elements = RNA.db_to_element_string(db)
    out = ['paired_stem' if i in partner else CONTEXT[e.lower()] for i,e in enumerate(elements)]
    return out,partner

class UnionFind:
    def __init__(self, keys):
        self.parent = {k:k for k in keys}
    def find(self,k):
        if self.parent[k] != k:
            self.parent[k] = self.find(self.parent[k])
        return self.parent[k]
    def union(self,a,b):
        a,b = self.find(a),self.find(b)
        if a != b:
            self.parent[max(a,b)] = min(a,b)

def load_pool():
    metadata = {r['family']:r for r in read_csv('families.csv')}
    grouped = collections.defaultdict(list)
    with SOURCE.open() as f:
        for line,r in enumerate(csv.DictReader(f),2):
            grouped[r['Whole sequence']].append({'family':r['Family'],'header':r['Header'],'source_line':line})
    clans = {}
    by_name = {r['name']:k for k,r in metadata.items()}
    for line in (ROOT.parent/'data/rfam-official/Rfam.clanin').read_text().splitlines():
        if line and not line.startswith('#'):
            clan,*names = line.split()
            for name in names:
                if name not in by_name:
                    raise ValueError(f'Unknown clan family {name}')
                clans[by_name[name]] = clan
    uf = UnionFind(metadata)
    clan_families = collections.defaultdict(list)
    for fam,clan in clans.items():
        clan_families[clan].append(fam)
    for fs in clan_families.values():
        for fam in fs[1:]:
            uf.union(fs[0],fam)
    for rows in grouped.values():
        fs = sorted({r['family'] for r in rows})
        for fam in fs[1:]:
            uf.union(fs[0],fam)
    return metadata,grouped,clans,uf

def split_of(group):
    v = int(hashlib.sha256(f"split-v1:{CFG['seed']}:{group}".encode()).hexdigest()[:16],16)/16**16
    a,b,_ = CFG['split_fractions']
    return 'train' if v<a else 'validation' if v<a+b else 'test'

def bin_of(n):
    return next((label for label,low,high in BINS if low<=n<=high),'under-50')

def inventory():
    metadata,grouped,clans,uf = load_pool()
    prior = {r['sequence'] for r in read_csv('sample_records.csv')}
    records,provenance,multifamily = [],[],[]
    for seq,rows in sorted(grouped.items()):
        fs = sorted({r['family'] for r in rows})
        ts = sorted({metadata[f]['type'].strip().rstrip(';') for f in fs})
        group = uf.find(fs[0])
        rec = {'sequence_id':sid(seq),'sequence':seq,'length':len(seq),'length_bin':bin_of(len(seq)),
               'acgu_only':int(not set(seq)-set(BASES)),'families':';'.join(fs),'family_types':'|'.join(ts),
               'primary_family':fs[0],'primary_type':metadata[fs[0]]['type'].strip().rstrip(';'),
               'clans':';'.join(sorted({clans[f] for f in fs if f in clans})),
               'family_group':group,'provisional_split':split_of(group),'record_count':len(rows),
               'pilot_prediction_evaluated':int(seq in prior)}
        records.append(rec)
        for r in rows:
            provenance.append({'sequence_id':rec['sequence_id'], **r})
        if len(fs)>1:
            multifamily.append(rec)
    write_csv('sequences.csv',records)
    write_csv('provenance.csv',provenance)
    write_csv('multifamily_sequences.csv',multifamily)
    totals,by_family,by_type = [],[],[]
    for label,low,high in RANGES:
        sub = [r for r in records if low<=r['length']<=high]
        acgu = [r for r in sub if r['acgu_only']]
        fs = set(f for r in acgu for f in r['families'].split(';'))
        totals.append({'range':label,'min_length':low,'max_length':high,'distinct_sequences_all_alphabets':len(sub),
                       'distinct_acgu_eligible':len(acgu),'acgu_sequence_records':sum(r['record_count'] for r in acgu),
                       'all_sequence_records':sum(r['record_count'] for r in sub),
                       'families_acgu':len(fs),'families_all_alphabets':len({f for r in sub for f in r['families'].split(';')}),
                       'multi_family_identical_acgu':sum(';' in r['families'] for r in acgu),
                       'confirmed_pilot_predictions':sum(r['pilot_prediction_evaluated'] for r in acgu)})
        family_associated = collections.defaultdict(list)
        for r in sub:
            for fam in r['families'].split(';'):
                family_associated[fam].append(r)
        for fam,associated in sorted(family_associated.items()):
            by_family.append({'range':label,'family':fam,'family_name':metadata[fam]['name'],
                              'family_type':metadata[fam]['type'],'clan':clans.get(fam,''),
                              'distinct_sequences':len(associated),'distinct_acgu':sum(r['acgu_only'] for r in associated)})
        type_sets = collections.defaultdict(set)
        for r in acgu:
            for fam in r['families'].split(';'):
                type_sets[metadata[fam]['type']].add(r['sequence_id'])
        for tp,ss in sorted(type_sets.items()):
            by_type.append({'range':label,'family_type':tp,'distinct_acgu_associated':len(ss),
                            'families':len({f for r in acgu if r['sequence_id'] in ss for f in r['families'].split(';') if metadata[f]['type']==tp})})
    write_csv('inventory_by_length.csv',totals)
    write_csv('inventory_by_family.csv',by_family)
    write_csv('inventory_by_type.csv',by_type)
    (ROOT/'inventory_metadata.json').write_text(json.dumps({'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
          'clan_file_sha256':hashlib.sha256((ROOT.parent/'data/rfam-official/Rfam.clanin').read_bytes()).hexdigest(),
          'families':len(metadata),'clans':len(set(clans.values())),'family_identity_clan_components':len({uf.find(f) for f in metadata}),
          'multi_family_identical_sequences':len(multifamily),'viennarna':RNA.__version__},indent=2))
    print(json.dumps(totals,indent=2),flush=True)

class Engine:
    def __init__(self):
        self.cache = {}
        self.folds,self.hits = 0,0
        self.seconds = 0.
    def get(self,seq):
        if seq in self.cache:
            self.hits += 1
            return self.cache[seq]
        start = time.perf_counter()
        result = fold(seq)
        self.seconds += time.perf_counter()-start
        self.folds += 1
        self.cache[seq] = result
        return result

def mutate(seq, edits):
    chars = list(seq)
    for pos,base in edits:
        chars[pos] = base
    return ''.join(chars)

def feasible(seq, target_pairs):
    return all(seq[i]+seq[j] in CANON for i,j in target_pairs)

def preferred_partner(seq, pos, new, partner):
    if pos not in partner:
        return None
    j = partner[pos]
    options = [b for b in BASES if b != seq[j] and new+b in CANON]
    wc = {'A':'U','U':'A','C':'G','G':'C'}[new]
    if wc in options:
        return j,wc
    return (j,options[0]) if options else None

def one_search(engine,damaged,target,pos,preferred,base_seconds):
    ps = pairs(target)
    all_edits = [(j,b) for j in range(len(damaged)) if j != pos for b in BASES if b != damaged[j]]
    possible = [e for e in all_edits if feasible(mutate(damaged,[e]),ps)]
    out = {'one_edit_total':len(all_edits),'one_edit_feasible':len(possible),
           'one_edit_pruned':len(all_edits)-len(possible),'one_edit_folded':0,'one_edit_cache_hits':0,
           'one_edit_complete':0,'one_edit_seconds':0.,'one_edit_repair':'','one_edit_status':'pending'}
    start = time.perf_counter()
    before_folds,before_hits = engine.folds,engine.hits
    category = None
    if preferred:
        candidate = mutate(damaged,[preferred])
        if feasible(candidate,ps) and engine.get(candidate)[0]==target:
            category = 'A'
            out.update(one_edit_repair=json.dumps([[preferred[0]+1,preferred[1]]]),one_edit_status='witness')
    if not category:
        if len(possible)*base_seconds > CFG['one_edit_predicted_seconds_gate']:
            out['one_edit_status'] = 'cost_gate_not_completed'
            category = 'U'
        else:
            for edit in possible:
                if time.perf_counter()-start > CFG['one_edit_seconds_limit']:
                    out['one_edit_status'] = 'wall_budget_not_completed'
                    category = 'U'
                    break
                if engine.get(mutate(damaged,[edit]))[0] == target:
                    category = 'B'
                    out.update(one_edit_repair=json.dumps([[edit[0]+1,edit[1]]]),one_edit_status='witness')
                    break
            if not category:
                category = 'C'
                out.update(one_edit_complete=1,one_edit_status='proven_absent')
    out.update(one_edit_folded=engine.folds-before_folds,one_edit_cache_hits=engine.hits-before_hits,
               one_edit_seconds=time.perf_counter()-start,category=category,
               optimality='k*=1' if category in {'A','B'} else 'k*>=2 (or no finite repair)' if category=='C' else 'one-edit status unknown')
    return out

def process_sequence(task):
    rec,strategy,selection_probability = task
    seq = rec['sequence']
    rng = random.Random(f"{CFG['seed']}:{strategy}:{rec['sequence_id']}:{rec['draw_id']}")
    engine = Engine()
    start = time.perf_counter()
    target,energy = engine.get(seq)
    target_seconds = engine.seconds
    classes,partner = contexts(target)
    grouped_contexts = collections.defaultdict(list)
    for i,c in enumerate(classes):
        grouped_contexts[c].append(i)
    results = []
    for trial in range(CFG['mutations_per_sequence']):
        if strategy=='uniform':
            pos = rng.randrange(len(seq))
            position_probability = 1/len(seq)
        else:
            label = rng.choice(sorted(grouped_contexts))
            pos = rng.choice(grouped_contexts[label])
            position_probability = 1/(len(grouped_contexts)*len(grouped_contexts[label]))
        new = rng.choice([b for b in BASES if b != seq[pos]])
        damaged = mutate(seq,[(pos,new)])
        before = engine.folds
        mutated_db,mut_energy = engine.get(damaged)
        ps,ms = pairs(target),pairs(mutated_db)
        disruptive = mutated_db != target
        instance = f"{strategy}:{rec['sequence_id']}:{trial}"
        row = {**rec,'instance_id':instance,'strategy':strategy,'trial':trial,
               'sequence_selection_probability':selection_probability,'position_draw_probability':position_probability,
               'sequence_probability_kind':'inclusion_without_replacement' if strategy=='uniform' else 'per_draw_with_replacement',
               'alternative_base_probability':1/3,'mutation_draw_probability':position_probability/3,
               'population_context_importance_weight':(1/len(seq))/position_probability,
               'damage_position_1based':pos+1,'original_base':seq[pos],'damaged_base':new,
               'mutation_type':seq[pos]+'>'+new,'target_structure':target,'target_energy':energy,
               'damaged_sequence':damaged,'damaged_structure':mutated_db,'damaged_mfe_energy':mut_energy,
               'structural_context':classes[pos],'partner_1based':partner[pos]+1 if pos in partner else '',
               'breaks_target_pair':int(pos in partner and new+seq[partner[pos]] not in CANON),
               'damage_bp_distance':len(ps^ms),'normalized_damage':len(ps^ms)/(len(ps)+len(ms)) if ps or ms else 0.,
               'disruptive':int(disruptive),'target_fold_seconds':target_seconds,
               'category':'N','optimality':'not disruptive','one_edit_complete':0,
               'one_edit_total':0,'one_edit_feasible':0,'one_edit_pruned':0,'one_edit_folded':0,
               'one_edit_cache_hits':0,'one_edit_seconds':0.,'one_edit_status':'not applicable','one_edit_repair':''}
        if disruptive:
            preferred = preferred_partner(seq,pos,new,partner)
            row['preferred_partner_edit'] = json.dumps([[preferred[0]+1,preferred[1]]]) if preferred else ''
            row.update(one_search(engine,damaged,target,pos,preferred,target_seconds))
        row['candidate_folds'] = engine.folds-before
        results.append(row)
    target_rec = {k:rec[k] for k in ['sequence_id','length','length_bin','families','family_types','family_group','provisional_split']}
    target_rec.update(strategy=strategy,target_structure=target,target_energy=energy,
                      prediction_usable=1,total_folds=engine.folds,cache_hits=engine.hits,
                      fold_seconds=engine.seconds,wall_seconds=time.perf_counter()-start)
    return results,target_rec


if __name__ == "__main__":
    assert RNA.__version__ == CFG["viennarna_version"]
    inventory()
