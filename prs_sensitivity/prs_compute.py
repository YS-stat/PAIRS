"""Polygenic scores for every CDR v9 participant with short-read whole-genome sequencing.

Scores (PGS Catalog, harmonized GRCh38 scoring files; none was trained on All of Us data):
  ckd  PGS002237  GPS_CKD (Khan et al., Nat Med 2022; the polygenic part of the eMERGE CKD score)
  cad  PGS003725  GPS_Mult (Patel et al., Nat Med 2023), coronary artery disease
  bmi  PGS005199  G23_BMI_2025_PRSCSx_META (Smit et al., Nat Med 2025; GIANT, eMERGE obesity score)
Genotypes: v9 ACAF-threshold BGEN files (v1.2, layout 2, zlib, 8-bit probabilities). Only the score variants are read,
as byte ranges taken from the .bgi index; a variant is used when its position and alleles match a score row. Dosage of
the effect allele from the genotype probabilities; a missing genotype gets the variant's mean dosage.
Output (row level, stays on the workbench): ~/prs_work/prs_v9_raw.parquet and an aggregate summary prs_v9_raw.json.
Usage: python3 prs_compute.py [--chroms 22] [--max-variants N] [--procs 14 --threads 8]
"""
import argparse
import gzip
import io
import json
import os
import sqlite3
import struct
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import numpy as np
import pandas as pd

BUCKET = 'vwb-aou-datasets-controlled'
BGEN = 'v9/wgs/short_read/snpindel/acaf_threshold/bgen/acaf_threshold.chr%s.bgen'
SCORES = {'ckd': 'PGS002237', 'cad': 'PGS003725', 'bmi': 'PGS005199'}
NAMES = list(SCORES)
SCORE_URL = ('https://ftp.ebi.ac.uk/pub/databases/spot/pgs/scores/%s/ScoringFiles/Harmonized/'
             '%s_hmPOS_GRCh38.txt.gz')
WORK = os.environ.get('PRS_WORK', os.path.expanduser('~/prs_work'))   # row-level files, on the workbench VM


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ------------------------------------------------------------------------------------------------ score files
def read_score(path):
    """Harmonized scoring file -> chr, pos, effect allele, other allele, weight (autosomes, unambiguous rows)."""
    with gzip.open(path, 'rt') as f:
        lines = [x for x in f if not x.startswith('#')]
    d = pd.read_csv(io.StringIO(''.join(lines)), sep='\t', dtype=str)
    other = d['other_allele'] if 'other_allele' in d else pd.Series(np.nan, index=d.index)
    if 'hm_inferOtherAllele' in d:
        other = other.fillna(d['hm_inferOtherAllele'])
    out = pd.DataFrame(dict(chr=d['hm_chr'], pos=pd.to_numeric(d['hm_pos'], errors='coerce'),
                            ea=d['effect_allele'].str.upper(), oa=other.str.upper(),
                            w=pd.to_numeric(d['effect_weight'], errors='coerce')))
    n0 = len(out)
    ok = (out.chr.isin([str(c) for c in range(1, 23)]) & out.pos.notna() & out.w.notna() & out.ea.notna()
          & out.oa.notna() & ~out.oa.str.contains('/', na=True))
    out = out[ok].copy()
    out['pos'] = out.pos.astype(np.int64)
    return out, n0


def score_table(score_dir):
    """All scores in one table keyed by (chr, pos, ea, oa) with one weight column per score."""
    parts, info = [], {}
    for name, pgs in SCORES.items():
        s, n0 = read_score(os.path.join(score_dir, '%s_hmPOS_GRCh38.txt.gz' % pgs))
        info[name] = dict(pgs_id=pgs, rows_in_file=n0, rows_usable=len(s))
        s = s.groupby(['chr', 'pos', 'ea', 'oa'], as_index=False)['w'].sum().rename(columns={'w': name})
        parts.append(s)
    t = parts[0]
    for s in parts[1:]:
        t = t.merge(s, on=['chr', 'pos', 'ea', 'oa'], how='outer')
    t[NAMES] = t[NAMES].fillna(0.0)
    return t, info


# ------------------------------------------------------------------------------------------------ BGEN access
def gcs_reader(path, user_project):
    from google.cloud import storage
    blob = storage.Client(project=user_project).bucket(BUCKET, user_project=user_project).blob(path)

    def read(offset, size):
        return blob.download_as_bytes(start=offset, end=offset + size - 1, checksum=None)
    return read


def file_reader(path):
    def read(offset, size):
        with open(path, 'rb') as f:
            f.seek(offset)
            return f.read(size)
    return read


def parse_variant(buf, n_samples):
    """One layout-2 variant block -> position, alleles, dosage of allele 2 (float32), missing mask."""
    p = 0
    for _ in range(3):                                    # variant id, rsid, chromosome
        p += 2 + struct.unpack_from('<H', buf, p)[0]
    pos = struct.unpack_from('<I', buf, p)[0]
    p += 4
    k = struct.unpack_from('<H', buf, p)[0]
    p += 2
    alleles = []
    for _ in range(k):
        la = struct.unpack_from('<I', buf, p)[0]
        alleles.append(buf[p + 4:p + 4 + la].decode())
        p += 4 + la
    c, dlen = struct.unpack_from('<II', buf, p)
    data = zlib.decompress(buf[p + 8:p + 4 + c])
    assert len(data) == dlen, 'decompressed length'
    n, kk = struct.unpack_from('<IH', data, 0)
    assert n == n_samples and kk == 2 and data[6] == 2 and data[7] == 2, 'not diploid biallelic'
    ploidy = np.frombuffer(data, np.uint8, n, 8)
    assert data[8 + n] == 0 and data[9 + n] == 8, 'phased data or not 8-bit'
    pr = np.frombuffer(data, np.uint8, 2 * n, 10 + n).reshape(n, 2).astype(np.float32) / 255.0
    miss = ploidy >= 128
    assert ((ploidy[~miss] & 127) == 2).all(), 'ploidy'
    dos2 = pr[:, 1] + 2.0 * (1.0 - pr[:, 0] - pr[:, 1])
    return pos, alleles, dos2, miss


def bgi_matches(bgi_path, chrom, scores):
    """Score rows of one chromosome matched to BGEN variants by position and alleles. Returns the jobs (offset, size,
    pos, allele1, allele2, coef[s], const[s]): score_s += coef_s * dosage(allele2) + const_s."""
    s = scores[scores.chr == str(chrom)]
    con = sqlite3.connect(bgi_path)
    con.execute('CREATE TEMP TABLE want (position INTEGER PRIMARY KEY)')
    con.executemany('INSERT INTO want VALUES (?)', [(int(x),) for x in np.unique(s.pos)])
    v = pd.read_sql_query('SELECT v.position, v.allele1, v.allele2, v.file_start_position AS offset, '
                          'v.size_in_bytes AS size FROM Variant v JOIN want w ON v.position = w.position', con)
    con.close()
    v['allele1'], v['allele2'] = v.allele1.str.upper(), v.allele2.str.upper()
    fwd = s.merge(v, left_on=['pos', 'oa', 'ea'], right_on=['position', 'allele1', 'allele2'])   # effect = allele 2
    rev = s.merge(v, left_on=['pos', 'ea', 'oa'], right_on=['position', 'allele1', 'allele2'])   # effect = allele 1
    for name in NAMES:
        fwd['c_' + name], fwd['k_' + name] = fwd[name], 0.0
        rev['c_' + name], rev['k_' + name] = -rev[name], 2.0 * rev[name]
    m = pd.concat([fwd, rev], ignore_index=True)
    cols = ['c_' + n for n in NAMES] + ['k_' + n for n in NAMES]
    jobs = m.groupby(['offset', 'size', 'position', 'allele1', 'allele2'], as_index=False)[cols].sum()
    matched = {n: dict(rows=int((m[n] != 0).sum()), abs_weight=float(m[n].abs().sum())) for n in NAMES}
    return jobs, matched, {n: float(s[n].abs().sum()) for n in NAMES}


def run_jobs(args):
    """Worker: fetch, parse and accumulate one block of jobs. Returns score sums, missing counts, variants used."""
    jobs, n_samples, path, user_project, threads, local = args
    read = file_reader(path) if local else gcs_reader(path, user_project)
    acc = np.zeros((len(NAMES), n_samples))                # one contiguous row per score
    nmiss = np.zeros(n_samples, np.int32)
    coef = jobs[['c_' + n for n in NAMES]].to_numpy()
    const = jobs[['k_' + n for n in NAMES]].to_numpy().sum(0)   # constant terms apply to every person
    offsets, sizes = jobs['offset'].to_numpy(np.int64), jobs['size'].to_numpy(np.int64)
    position = jobs['position'].to_numpy(np.int64)
    a1, a2 = jobs['allele1'].to_numpy(), jobs['allele2'].to_numpy()

    def fetch(i):
        for attempt in range(6):
            try:
                return read(int(offsets[i]), int(sizes[i]))
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(2 ** attempt)
    used, chunk = 0, 4 * threads                            # bounded number of buffers in memory
    with ThreadPoolExecutor(threads) as ex:
        for start in range(0, len(jobs), chunk):
            idx = range(start, min(start + chunk, len(jobs)))
            for i, buf in zip(idx, ex.map(fetch, idx)):
                pos, alleles, dos2, miss = parse_variant(buf, n_samples)
                assert pos == position[i] and alleles[0].upper() == a1[i] and alleles[1].upper() == a2[i]
                if miss.any():
                    dos2 = dos2.copy()
                    dos2[miss] = dos2[~miss].mean() if (~miss).any() else 0.0
                    nmiss += miss
                for s in np.flatnonzero(coef[i]):
                    acc[s] += coef[i, s] * dos2
                used += 1
    acc += const[:, None]
    return acc, nmiss, used


def sample_ids(sample_text):
    rows = sample_text.splitlines()[2:]                    # two header lines
    return np.array([int(x.split()[0]) for x in rows if x.strip()], np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--chroms', default=','.join(str(c) for c in range(1, 23)))
    ap.add_argument('--max-variants', type=int, default=0, help='smoke test: first N matched variants per chromosome')
    ap.add_argument('--procs', type=int, default=14)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--out', default='prs_v9_raw')
    ap.add_argument('--local-bgen', default='', help='test only: local BGEN path pattern with %%s for the chromosome')
    a = ap.parse_args()
    os.makedirs(os.path.join(WORK, 'scores'), exist_ok=True)
    os.makedirs(os.path.join(WORK, 'tmp'), exist_ok=True)
    project = os.environ.get('GOOGLE_CLOUD_PROJECT', '')
    for pgs in SCORES.values():
        dst = os.path.join(WORK, 'scores', '%s_hmPOS_GRCh38.txt.gz' % pgs)
        if not os.path.exists(dst):
            import urllib.request
            urllib.request.urlretrieve(SCORE_URL % (pgs, pgs), dst)
    scores, info = score_table(os.path.join(WORK, 'scores'))
    log('score rows', {k: v['rows_usable'] for k, v in info.items()}, 'union', len(scores))
    if a.local_bgen:
        client = None
    else:
        from google.cloud import storage
        client = storage.Client(project=project).bucket(BUCKET, user_project=project)
    acc = nmiss = ids = None
    summary = dict(scores=info, chromosomes={})
    for chrom in a.chroms.split(','):
        t0 = time.time()
        path = (a.local_bgen % chrom) if a.local_bgen else BGEN % chrom
        bgi = path + '.bgi' if a.local_bgen else os.path.join(WORK, 'tmp', 'chr%s.bgen.bgi' % chrom)
        if not a.local_bgen:
            client.blob(BGEN % chrom + '.bgi').download_to_filename(bgi)
            text = client.blob((BGEN % chrom)[:-5] + '.sample').download_as_text()
        else:
            text = open(path[:-5] + '.sample').read()
        chrom_ids = sample_ids(text)
        if ids is None:
            ids = chrom_ids
            acc, nmiss = np.zeros((len(NAMES), len(ids))), np.zeros(len(ids), np.int32)
        assert np.array_equal(ids, chrom_ids), 'sample order differs between chromosomes'
        jobs, matched, total = bgi_matches(bgi, chrom, scores)
        if not a.local_bgen:
            os.remove(bgi)
        if a.max_variants:
            jobs = jobs.iloc[:a.max_variants]
        blocks = np.array_split(np.arange(len(jobs)), max(1, min(a.procs, len(jobs))))
        tasks = [(jobs.iloc[b].reset_index(drop=True), len(ids), path, project, a.threads, bool(a.local_bgen))
                 for b in blocks if len(b)]
        used = 0
        with Pool(len(tasks)) as pool:
            for part_acc, part_miss, part_used in pool.imap_unordered(run_jobs, tasks):
                acc += part_acc
                nmiss += part_miss
                used += part_used
        summary['chromosomes'][chrom] = dict(bgen_variants_read=used, matched=matched, score_abs_weight=total,
                                             seconds=round(time.time() - t0))
        log('chr%s' % chrom, 'variants read', used, {n: matched[n]['rows'] for n in NAMES}, round(time.time() - t0), 's')
    out = pd.DataFrame(acc.T, columns=['prs_%s_raw' % n for n in NAMES])
    out.insert(0, 'person_id', ids)
    nvar = sum(c['bgen_variants_read'] for c in summary['chromosomes'].values())
    out['missing_genotype_fraction'] = nmiss / max(nvar, 1)
    out.to_parquet(os.path.join(WORK, a.out + '.parquet'), index=False)
    for n in NAMES:
        tot = sum(c['score_abs_weight'][n] for c in summary['chromosomes'].values())
        got = sum(c['matched'][n]['abs_weight'] for c in summary['chromosomes'].values())
        rows = sum(c['matched'][n]['rows'] for c in summary['chromosomes'].values())
        summary['scores'][n].update(rows_matched=rows, abs_weight_matched_share=got / tot if tot else float('nan'))
    summary.update(persons=int(len(ids)), variants_read=int(nvar),
                   mean_missing_genotype_fraction=float(out.missing_genotype_fraction.mean()))
    with open(os.path.join(WORK, a.out + '.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    log('done', {n: summary['scores'][n].get('abs_weight_matched_share') for n in NAMES})


if __name__ == '__main__':
    main()
