#!/usr/bin/env python3
"""
Parse `logs/*/train.log` to extract final Test F1 (or Seqeval F1) and summarize groups.

Usage:
  python parse_logs.py --logs_dir logs --out_csv log_f1_summary.csv

This will scan each subdirectory under `logs_dir`, read `train.log`, find the last occurrence
of lines containing 'Test f1 score' or 'Seqeval F1' or 'Test f1', extract a float, and aggregate
results. Grouping is inferred by substring: directories containing 'withcap' vs 'nocap'.
"""
import os
import re
import argparse
import csv
import numpy as np
from glob import glob


def extract_f1_from_text(text):
    # Look for Seqeval F1 lines first
    m = re.findall(r"Seqeval F1[: ]+([0-9]*\.?[0-9]+)", text)
    if m:
        return float(m[-1])
    m = re.findall(r"Test f1 score[: ]+([0-9]*\.?[0-9]+)", text)
    if m:
        return float(m[-1])
    # also try patterns like 'Test f1: 0.1234' or 'test_f1 0.1234'
    m = re.findall(r"test[_ ]?f1[: ]+([0-9]*\.?[0-9]+)", text, flags=re.IGNORECASE)
    if m:
        return float(m[-1])
    # try lines in classification report 'micro avg' f1 score line
    m = re.findall(r"micro avg\s+[0-9\.]+\s+[0-9\.]+\s+([0-9]*\.?[0-9]+)", text)
    if m:
        return float(m[-1])
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--logs_dir', default='logs')
    p.add_argument('--out_csv', default='log_f1_summary.csv')
    args = p.parse_args()

    logdirs = sorted([d for d in glob(os.path.join(args.logs_dir, '*')) if os.path.isdir(d)])
    rows = []
    for d in logdirs:
        logf = os.path.join(d, 'train.log')
        if not os.path.isfile(logf):
            continue
        with open(logf, 'r', encoding='utf-8', errors='ignore') as f:
            txt = f.read()
        f1 = extract_f1_from_text(txt)
        rows.append((os.path.basename(d), f1, logf))

    # write CSV
    with open(args.out_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['logdir', 'f1', 'logpath'])
        for r in rows:
            writer.writerow(r)

    # summarise groups
    def mean_std(vals):
        arr = np.array([v for v in vals if v is not None], dtype=float)
        if arr.size == 0:
            return None, None
        return float(arr.mean()), float(arr.std(ddof=1)) if arr.size>1 else 0.0

    withcap = [r[1] for r in rows if 'withcap' in r[0]]
    nocap = [r[1] for r in rows if 'nocap' in r[0]]
    other = [r[1] for r in rows if ('withcap' not in r[0] and 'nocap' not in r[0])]

    print('Total logdirs scanned:', len(rows))
    print('withcap count:', len(withcap), 'nocap count:', len(nocap), 'other:', len(other))
    m1, s1 = mean_std(withcap)
    m2, s2 = mean_std(nocap)
    m3, s3 = mean_std(other)
    print('withcap mean/std:', m1, s1)
    print('nocap mean/std :', m2, s2)
    if m3 is not None:
        print('other mean/std  :', m3, s3)

    print('\nDetailed results written to', args.out_csv)


if __name__ == '__main__':
    main()
