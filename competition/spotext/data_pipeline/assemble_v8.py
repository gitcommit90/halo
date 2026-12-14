"""Assemble halo_ds_v8_halo (train.jsonl + validation.jsonl) and probe_cal_v8.jsonl.gz in the halo_ds schema {text, spans}.

train  = human_76k + human_173k (one span [0, len, 0])
       + valid AI mirrors from the four mirror files (one span [0, len, 1])
       + v1-v7 AI / AI-assisted / mixed replay (replay_v1v7.jsonl.gz from inventory_replay.py, spans unchanged)
       minus the probe-calibration holdout.
validation = v7 halo_ds_v7_halo/validation.jsonl unchanged (as v7 kept v6's).
probe_cal_v8 = stratified holdout of ~HOLDOUT_PAIRS human targets plus every valid mirror of each, across 9 categories
       (stackexchange, pubmed, creative, reference, reviews, web, news, professional, essays incl. learner essays)
       x 5 length buckets, for probe refitting alongside val_v3.

Screens (same functions as v7/inventory/work/screen/screen.py):
  humans  : strict on proj, det, detpe, prior, cap50k, cap50kerr; substantive on acq (re-verified here).
  mirrors : strict on proj, det, detpe, cap50k, cap50kerr; substantive (no exact/prefix, < 10% 8-grams) on prior, acq;
            mirror id must be a target of the matching target file; < 50% of its 8-grams copied from its target;
            generator not reserved; not identical to any human row.
Hygiene (any failure aborts): schema {text, spans}; integer spans in bounds, ordered, non-overlapping, labels 0-2;
  no duplicate normalized text in train; no train text in validation, val_v3, probe_cal or the CLASSE holdout
  (normalized hash, and >= 50% 8-gram containment); no blocked source and no reserved generator among new rows;
  human_76k and human_173k disjoint.

  python assemble_v8.py                      # production: all four mirror files must exist
  python assemble_v8.py --dry-run            # any missing mirror file is skipped; writes to dryrun_out/
"""
import argparse, collections, gzip, hashlib, importlib.util, json, os, random, re, sys, time
import numpy as np

M = '/home/tux/spotext-mission'
V8 = f'{M}/v8'
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('inv_screen', f'{M}/v7/inventory/work/screen/screen.py')
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)

ap = argparse.ArgumentParser()
ap.add_argument('--dry-run', action='store_true')
ap.add_argument('--out', default=None)
ap.add_argument('--holdout-pairs', type=int, default=5000)
ap.add_argument('--seed', type=int, default=20261214)
ap.add_argument('--replay-substantive', action='store_true',
                help='also replay v1-v7 rows that fail the strict eval screen only on shared 8-grams (< 10%)')
A = ap.parse_args()
OUT = A.out or (f'{HERE}/dryrun_out' if A.dry_run else f'{HERE}/halo_ds_v8_halo')

HUMAN = [f'{V8}/data/human_76k.jsonl.gz', f'{V8}/data/human_173k.jsonl.gz']
MIRRORS = [  # (mirror file, its target file)
    (f'{V8}/mirrors_opencode/mirrors_opencode_11k.jsonl.gz', f'{V8}/data/targets_opencode_11k.jsonl'),
    (f'{V8}/mirrors_inf/mirrors_inf_4k.jsonl.gz', f'{V8}/data/targets_inf_4k.jsonl'),
    (f'{V8}/mirrors_opencode/mirrors_opencode_26k.jsonl.gz', f'{V8}/data/targets_opencode_26k.jsonl'),
    (f'{V8}/mirrors_inf/mirrors_inf_8k.jsonl.gz', f'{V8}/data/targets_inf_8k.jsonl'),
]
REPLAY = f'{HERE}/replay_v1v7.jsonl.gz'
REPLAY_EXTRA = f'{HERE}/replay_v1v7_evalsub_extra.jsonl.gz'
VALIDATION = f'{M}/v7/build/halo_ds_v7_halo/validation.jsonl'
VAL_V3 = f'{M}/halo3/v3_data/halo_ds/val_v3.jsonl'
CLASSE_HOLDOUT = f'{M}/v7/build/out/holdout_classe.jsonl.gz'
ACQ_DIR = '/home/tux/spotextdata/pre2022_writing_250k_dedupe/index'
EV6 = ['proj', 'det', 'detpe', 'prior', 'cap50k', 'cap50kerr']
EVAL5 = ['proj', 'det', 'detpe', 'cap50k', 'cap50kerr']
SUB = 0.10
RESERVED = ('gpt-6.1-sol', 'gpt-6.1-terra')
BLOCKED = ('pelic', 'persuade', 'ellipse', 'icnale', 'toefl', 'aaec', 'amazon', 'yelp', 'blog_authorship', 'blog authorship')
CAT9 = {'se': 'stackexchange', 'pubmed': 'pubmed', 'learner': 'essays', 'essays': 'essays', 'creative': 'creative',
        'reference': 'reference', 'reviews': 'reviews', 'web': 'web', 'news': 'news', 'professional': 'professional'}
BUCKETS = [('50-99', 50, 99), ('100-149', 100, 149), ('150-199', 150, 199), ('200-299', 200, 299), ('300-500', 300, 500)]


def nh(t):
    return hashlib.sha256(S.norm(t).encode()).hexdigest()[:16]


def lenb(n):
    if n < 50:
        return '<50'
    for name, lo, hi in BUCKETS:
        if lo <= n <= hi:
            return name
    return '500+'


def jl(p):
    op = gzip.open(p, 'rt') if p.endswith('.gz') else open(p)
    with op as f:
        for l in f:
            if l.strip():
                yield json.loads(l)


def load_acq():
    ix = S.Index.__new__(S.Index)
    ix.name = 'acq'; ix.g = np.load(f'{ACQ_DIR}/idx_acq_grams.npy')
    ex = json.load(open(f'{ACQ_DIR}/idx_acq_exact.json')); ix.h, ix.p = set(ex['hashes']), set(ex['prefixes'])
    return ix


def screen(idxs, t, strict_names):
    """Returns list of failing index names: strict for strict_names, substantive for the rest."""
    cg = np.unique(S.grams(S.words(t)))
    bad = []
    for ix in idxs:
        rule, frac = ix.check(t, cg)
        if ix.name in strict_names:
            if rule is not None:
                bad.append(f'{ix.name}:{rule}')
        elif rule in ('exact', 'prefix') or frac >= SUB:
            bad.append(f'{ix.name}:{rule}:{frac:.2f}')
    return bad


def gram_set(t):
    return set(S.grams(S.words(t)).tolist())


def main():
    t0 = time.time()
    rng = random.Random(A.seed)
    log = lambda *a: print(*a, f't+{time.time() - t0:.0f}s', flush=True)
    os.makedirs(OUT, exist_ok=True)
    missing = [m for m, _ in MIRRORS if not os.path.exists(m)]
    if missing and not A.dry_run:
        raise SystemExit(f'mirror files missing: {missing}')
    for p in HUMAN + [REPLAY, VALIDATION, VAL_V3, CLASSE_HOLDOUT] + [t for _, t in MIRRORS]:
        assert os.path.exists(p), p

    idxs = [S.Index(n) for n in EV6] + [load_acq()]
    log('indexes loaded')

    # ---- humans
    humans, hstat = [], collections.Counter()
    hashes76 = set()
    for k, p in enumerate(HUMAN):
        for r in jl(p):
            r['cat9'] = CAT9[r['group']]
            r['nhash'] = nh(r['text'])
            if k == 0:
                hashes76.add(r['nhash'])
            else:
                assert r['nhash'] not in hashes76, 'human_76k and human_173k overlap'
            humans.append(r)
    assert len({r['nhash'] for r in humans}) == len(humans), 'duplicate human text'
    assert len({r['id'] for r in humans}) == len(humans), 'duplicate human id'
    for r in humans:
        bad = screen(idxs, r['text'], EV6)
        assert not bad, ('human fails screen', r['id'], bad)
        assert not any(b in f"{r.get('source', '')} {r.get('category', '')}".lower() for b in BLOCKED), r['id']
        hstat[(r['cat9'], r['bucket'])] += 1
    log('humans', len(humans), 'all pass the screen')
    hby_id = {r['id']: r for r in humans}
    hhash = {r['nhash'] for r in humans}

    # ---- mirrors
    mirrors, mdrop, mfile = [], collections.Counter(), {}
    seen_m = set()
    for mp, tp in MIRRORS:
        if not os.path.exists(mp):
            mfile[os.path.basename(mp)] = 'MISSING (dry run)'
            continue
        tids = {r['id'] for r in jl(tp)}
        c = collections.Counter()
        for m in jl(mp):
            c['rows'] += 1
            tid = m.get('id') or m.get('target_id') or m.get('src_id')
            t = (m.get('text') or '').strip()
            model = str(m.get('model') or '')
            why = None
            if tid not in tids:
                why = 'not_a_target_of_this_file'
            elif not t or len(t.split()) < 20:
                why = 'empty_or_short'
            elif any(x in model.lower() for x in RESERVED):
                why = 'reserved_generator'
            else:
                h = nh(t)
                if h in hhash:
                    why = 'identical_to_human'
                elif h in seen_m:
                    why = 'duplicate_mirror'
                else:
                    tg = gram_set(hby_id[tid]['text']); mg = gram_set(t)
                    if mg and len(mg & tg) / len(mg) >= 0.5:
                        why = 'copies_target'
                    else:
                        bad = screen(idxs, t, EVAL5)
                        if bad:
                            why = 'screen:' + ','.join(sorted({b.split(':')[0] for b in bad}))
            if why:
                c['drop:' + why] += 1; mdrop[why] += 1
                continue
            seen_m.add(h)
            c['kept'] += 1
            mirrors.append({'tid': tid, 'text': t, 'model': model, 'provider': m.get('provider'), 'nhash': h,
                            'file': os.path.basename(mp), 'cat9': hby_id[tid]['cat9'], 'bucket': hby_id[tid]['bucket']})
        mfile[os.path.basename(mp)] = dict(c)
        log('mirrors', os.path.basename(mp), dict(c))

    # ---- probe-calibration holdout: stratified human targets with >= 1 valid mirror, plus all their mirrors
    by_tid = collections.defaultdict(list)
    for m in mirrors:
        by_tid[m['tid']].append(m)
    strata = collections.defaultdict(list)
    for tid in sorted(by_tid):
        h = hby_id[tid]; strata[(h['cat9'], h['bucket'])].append(tid)
    npool = sum(len(v) for v in strata.values())
    n_pairs = min(A.holdout_pairs, npool)
    quota = {k: len(v) * n_pairs / max(npool, 1) for k, v in strata.items()}
    base = {k: int(v) for k, v in quota.items()}
    for k in sorted(quota, key=lambda k: -(quota[k] - base[k]))[:n_pairs - sum(base.values())]:
        base[k] += 1
    hold_ids = set()
    for k, v in strata.items():
        v = v[:]; rng.shuffle(v); hold_ids.update(v[:base[k]])
    probe = []
    for tid in sorted(hold_ids):
        h = hby_id[tid]
        probe.append({'id': tid, 'pair_id': tid, 'label': 'human', 'y': 0, 'category': h['cat9'], 'bucket': h['bucket'],
                      'source': h.get('source'), 'model': None, 'text': h['text']})
        for m in by_tid[tid]:
            probe.append({'id': f"mirror:{m['model']}:{tid}", 'pair_id': tid, 'label': 'ai', 'y': 1, 'category': m['cat9'],
                          'bucket': m['bucket'], 'source': h.get('source'), 'model': m['model'], 'text': m['text']})
    rng.shuffle(probe)
    log('probe holdout pairs', len(hold_ids), 'rows', len(probe))

    # ---- train rows
    rows = []
    for h in humans:
        if h['id'] in hold_ids:
            continue
        t = h['text']
        rows.append(({'text': t, 'spans': [[0, len(t), 0]]}, {'part': 'v8_human', 'cat9': h['cat9'], 'bucket': h['bucket'],
                                                          'source': h.get('source'), 'id': h['id']}))
    for m in mirrors:
        if m['tid'] in hold_ids:
            continue
        t = m['text']
        rows.append(({'text': t, 'spans': [[0, len(t), 1]]}, {'part': 'v8_mirror', 'cat9': m['cat9'], 'bucket': m['bucket'],
                                                          'model': m['model'], 'provider': m['provider'], 'tid': m['tid'],
                                                          'file': m['file']}))
    new_hash = {nh(r['text']) for r, _ in rows}
    rdrop = collections.Counter()
    for r in [*jl(REPLAY), *(jl(REPLAY_EXTRA) if A.replay_substantive else [])]:
        if nh(r['text']) in new_hash:
            rdrop['duplicate_of_new_row'] += 1
            continue
        prov = dict(r['_prov'])
        prov['orig_part'] = prov.pop('part', None)
        rows.append(({'text': r['text'], 'spans': r['spans']}, {**prov, 'part': 'replay', 'ver': r['_ver'], 'cls': r['_cls']}))
    log('train rows before hygiene', len(rows), 'replay dropped', dict(rdrop))

    # ---- hygiene
    val = [r['text'] for r in jl(VALIDATION)]
    v3 = [r['text'] for r in jl(VAL_V3)]
    classe = [r['text'] for r in jl(CLASSE_HOLDOUT)]
    heldout = {'validation': val, 'val_v3': v3, 'probe_cal': [p['text'] for p in probe], 'classe_holdout': classe}
    held_h = {k: {nh(t) for t in v} for k, v in heldout.items()}
    held_g = {k: np.unique(np.concatenate([S.grams(S.words(t)) for t in v] + [np.zeros(0, np.uint64)])) for k, v in heldout.items()}
    def leak(t, h):
        cg = np.unique(S.grams(S.words(t)))
        out = []
        for k in heldout:
            if h in held_h[k]:
                out.append(f'{k}_exact')
            elif len(cg) and len(held_g[k]):
                pos = np.searchsorted(held_g[k], cg); pos[pos >= len(held_g[k])] = 0
                if (held_g[k][pos] == cg).mean() >= 0.5:
                    out.append(f'{k}_8gram50')
        return out

    # pass 1: remove train rows that duplicate or leak into held-out sets (reported by part)
    leak_drop, seen, kept_rows = collections.Counter(), set(), []
    for r, p in rows:
        h = nh(r['text'])
        if h in seen:
            leak_drop[(p['part'], 'duplicate_in_train')] += 1
            continue
        lk = leak(r['text'], h)
        if lk:
            for x in lk:
                leak_drop[(p['part'], x)] += 1
            continue
        seen.add(h)
        kept_rows.append((r, p))
    rows = kept_rows
    log('removed for duplication/held-out leakage', {f'{a}|{b}': v for (a, b), v in leak_drop.items()})

    # pass 2: independent verification of every train row
    chk = collections.Counter()
    seen = set()
    for r, p in rows:
        assert set(r) == {'text', 'spans'}, r.keys()
        t = r['text']; last = 0
        assert t and r['spans'], p
        for a, b, c in r['spans']:
            assert all(isinstance(x, int) for x in (a, b, c)) and 0 <= a < b <= len(t) and a >= last and c in (0, 1, 2), (p, r['spans'])
            last = b
        h = nh(t)
        if h in seen:
            chk['duplicate_in_train'] += 1
        seen.add(h)
        for x in leak(t, h):
            chk[x] += 1
        if p['part'] != 'replay':
            if any(x in f"{p.get('source', '')} {p.get('cat9', '')}".lower() for x in BLOCKED):
                chk['blocked_source_new'] += 1
            if any(x in str(p.get('model', '')).lower() for x in RESERVED):
                chk['reserved_generator'] += 1
    assert not chk, f'hygiene failure: {dict(chk)}'
    log('hygiene passed')

    rng.shuffle(rows)
    with open(f'{OUT}/train.jsonl', 'w') as f, open(f'{OUT}/train_with_provenance.jsonl', 'w') as fp:
        for r, p in rows:
            f.write(json.dumps(r) + '\n'); fp.write(json.dumps({**r, **p}) + '\n')
    with open(f'{OUT}/validation.jsonl', 'w') as f:
        for l in open(VALIDATION):
            f.write(l)
    with gzip.open(f'{OUT}/probe_cal_v8.jsonl.gz', 'wt') as f:
        for p in probe:
            f.write(json.dumps(p) + '\n')

    def cls(r):
        labs = {c for _, _, c in r['spans']}
        return {0: 'human', 1: 'ai', 2: 'assisted'}[labs.pop()] if len(labs) == 1 else 'mixed'
    sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
    man = dict(dry_run=A.dry_run, seed=A.seed, replay_substantive=A.replay_substantive, n_train=len(rows), n_validation=len(val), n_probe_cal=len(probe),
               probe_pairs=len(hold_ids), probe_by_label=dict(collections.Counter(p['label'] for p in probe)),
               probe_by_category={f"{a}|{b}": v for (a, b), v in sorted(collections.Counter((p['category'], p['label']) for p in probe).items())},
               by_part=dict(collections.Counter(p['part'] for _, p in rows)),
               by_class=dict(collections.Counter(cls(r) for r, _ in rows)),
               by_part_class={f'{a}|{b}': v for (a, b), v in sorted(collections.Counter((p['part'], cls(r)) for r, p in rows).items())},
               by_part_length={f'{a}|{b}': v for (a, b), v in sorted(collections.Counter((p['part'], lenb(len(r['text'].split()))) for r, p in rows).items())},
               human_by_category={f'{a}|{b}': v for (a, b), v in sorted(hstat.items())},
               mirrors_by_file=mfile, mirrors_dropped=dict(mdrop),
               mirrors_kept_by_model=dict(collections.Counter(m['model'] for m in mirrors)),
               replay_dropped=dict(rdrop), removed_for_leakage={f'{a}|{b}': v for (a, b), v in sorted(leak_drop.items())}, missing_mirror_files=missing,
               hygiene={'schema_keys': ['text', 'spans'], 'spans_valid': True, 'duplicate_in_train': 0,
                        'overlap_validation_val_v3_probe_cal_classe': 0, 'blocked_source_new': 0, 'reserved_generators': 0,
                        'humans_pass_screen': 'strict proj/det/detpe/prior/cap50k/cap50kerr + substantive acq',
                        'mirrors_pass_screen': 'strict proj/det/detpe/cap50k/cap50kerr + substantive prior/acq'},
               sha256={n: sha(f'{OUT}/{n}') for n in ('train.jsonl', 'validation.jsonl', 'probe_cal_v8.jsonl.gz')})
    json.dump(man, open(f'{OUT}/manifest.json', 'w'), indent=1)
    print(json.dumps({k: man[k] for k in ('n_train', 'n_validation', 'n_probe_cal', 'by_part', 'by_class', 'mirrors_dropped', 'sha256')}, indent=1))
    log('done')


if __name__ == '__main__':
    main()
