"""Project official Stockholm consensus annotations onto ungapped seed sequences."""
import collections
import csv
import datetime
import gzip
import hashlib
import json
import re
import string
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / 'data/rfam-official'
ARCHIVE = DATA / 'Rfam.seed.gz'

def wuss_pairs(ss):
    openings = '(<[{' + string.ascii_uppercase
    closings = ')>]}' + string.ascii_lowercase
    match = dict(zip(closings, openings))
    stacks = {x: [] for x in openings}
    result = []
    for i, c in enumerate(ss):
        if c in stacks:
            stacks[c].append(i)
        elif c in match:
            opening = match[c]
            if not stacks[opening]:
                raise ValueError(f'Unmatched WUSS closing {c} at {i}')
            result.append((stacks[opening].pop(), i, opening if opening.isalpha() else ''))
        elif c not in '._-,:~':
            raise ValueError(f'Unknown WUSS symbol {c}')
    if any(stacks.values()):
        raise ValueError('Unmatched WUSS opening')
    return sorted(result)

def crossing(a, b):
    i,j = a[:2]
    k,l = b[:2]
    return i < k < j < l or k < i < l < j

def has_crossings(ps):
    stack = []
    for i,j,*_ in ps:
        while stack and i > stack[-1]:
            stack.pop()
        if stack and j > stack[-1]:
            return True
        stack.append(j)
    return False

def project(aligned, consensus_pairs):
    # Insertion residues (lower case) are retained; alignment gaps are removed.
    positions = {i: n for n,i in enumerate(i for i,c in enumerate(aligned) if c not in '.-~')}
    seq = ''.join(c for c in aligned if c not in '.-~').upper().replace('T','U')
    retained = [(positions[i],positions[j],pk) for i,j,pk in consensus_pairs if i in positions and j in positions]
    primary_crosses = has_crossings([p for p in retained if not p[2]])
    annotation = ['.'] * len(seq)
    levels = [[] for _ in range(4)]
    brackets = [('(',')'),('[',']'),('{','}'),('<','>')]
    for i,j,pk in retained:
        if pk:
            annotation[i], annotation[j] = pk, pk.lower()
        elif not primary_crosses:
            annotation[i], annotation[j] = '(',')'
        else:
            for level, existing in enumerate(levels):
                if not any(crossing((i,j), p) for p in existing):
                    existing.append((i,j))
                    annotation[i],annotation[j] = brackets[level]
                    break
            else:
                raise ValueError('Too many crossing primary WUSS levels')
    return seq, ''.join(annotation), len(consensus_pairs)-len(retained), sum(bool(p[2]) for p in retained)

def families():
    seqs = collections.defaultdict(list)
    ss = []
    gf = collections.defaultdict(list)
    # The release includes legacy non-UTF-8 author metadata; sequence/WUSS text is ASCII.
    with gzip.open(ARCHIVE, 'rt', encoding='latin-1') as f:
        for line in f:
            line = line.strip()
            if line == '//':
                yield {k:' '.join(v) for k,v in gf.items()}, {k:''.join(v) for k,v in seqs.items()}, ''.join(ss)
                seqs,ss,gf = collections.defaultdict(list),[],collections.defaultdict(list)
            elif line.startswith('#=GF '):
                _,key,value = line.split(maxsplit=2)
                gf[key].append(value)
            elif line.startswith('#=GC SS_cons '):
                ss.append(line.split()[2])
            elif line and not line.startswith('#'):
                name, seq = line.split()
                seqs[name].append(seq)
    if seqs or gf or ss:
        raise ValueError('Unterminated Stockholm family')

def main():
    from structure_pairs import pairs
    # Projection must remove both endpoints of gapped pairs and preserve crossings.
    assert project('AC-GU', wuss_pairs('<<.>>'))[:2] == ('ACGU','(())')
    assert project('A--GU', wuss_pairs('<<.>>'))[:2] == ('AGU','(.)')
    assert pairs(project('ACGU', wuss_pairs('<A>a'))[1]) == {(0,2),(1,3)}
    counts = collections.Counter()
    inventory = []
    lengths = []
    unique = set()
    symbols = collections.Counter()
    fields = ['Family','Family name','Header','Whole length','Whole sequence','Whole structure',
              'Consensus pairs lost to gaps','Annotated pseudoknot pairs','Structure source']
    with (DATA/'seed_sequences.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for gf, seqs, ss in families():
            acc = gf['AC']
            if not ss:
                raise ValueError(f'{acc} missing SS_cons')
            ps = wuss_pairs(ss)
            counts['families'] += 1
            counts['families_with_pseudoknots'] += any(p[2] for p in ps)
            symbols.update(ss)
            inventory.append({'family':acc,'name':gf['ID'],'sequence_count':len(seqs),
                              'alignment_length':len(ss),'structure_source':gf.get('SS',''),
                              'sequence_source':gf.get('SE',''),'type':gf.get('TP',''),
                              'consensus_pairs':len(ps),'consensus_pseudoknot_pairs':sum(bool(p[2]) for p in ps)})
            for name, aligned in seqs.items():
                if len(aligned) != len(ss):
                    raise ValueError(f'{acc} {name}: alignment length mismatch')
                seq,db,lost,pk = project(aligned,ps)
                coords = {i:n for n,i in enumerate(i for i,c in enumerate(aligned) if c not in '.-~')}
                expected = {(coords[i],coords[j]) for i,j,_ in ps if i in coords and j in coords}
                assert pairs(db) == expected, (acc,name,'Projection changed base-pair identities')
                writer.writerow({'Family':acc,'Family name':gf['ID'],'Header':name,'Whole length':len(seq),
                                 'Whole sequence':seq,'Whole structure':db,'Consensus pairs lost to gaps':lost,
                                 'Annotated pseudoknot pairs':pk,'Structure source':gf.get('SS','')})
                counts['seed_sequence_records'] += 1
                counts['records_with_ambiguous_bases'] += bool(set(seq)-set('ACGU'))
                counts['records_with_pseudoknot_pairs'] += bool(pk)
                counts['consensus_pairs_lost_to_gaps'] += lost
                lengths.append(len(seq))
                unique.add(seq)
    lengths.sort()
    release = re.search(r'Release ([0-9.]+)', (DATA/'README').read_text()).group(1)
    audit = {'release':release, **counts, 'unique_ungapped_sequences':len(unique),
             'record_length_quantiles':{str(q):lengths[int(q*(len(lengths)-1))] for q in [0,.25,.5,.75,.9,.99,1]},
             'wuss_symbols':dict(symbols),
             'projection':'Keep all nongap residues, including lowercase insertions; uppercase and T→U. Retain each SS_cons pair only if both columns have residues. Remove a pair when either endpoint is gapped; do not reconnect it. Preserve explicit WUSS pseudoknot pairs.'}
    (ROOT/'audit.json').write_text(json.dumps(audit,indent=2))
    with (ROOT/'families.csv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(inventory[0]))
        w.writeheader()
        w.writerows(inventory)
    manifest = {'downloaded_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
                'base_url':'https://ftp.ebi.ac.uk/pub/databases/Rfam/CURRENT/', 'release':release,
                'files':{p.name:{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
                         for p in sorted(DATA.iterdir()) if p.is_file() and p.name != 'manifest.json'}}
    (DATA/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(audit,indent=2))

if __name__ == '__main__':
    main()
