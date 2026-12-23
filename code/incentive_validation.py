"""Draw the stratified sample of human tweets used to validate the incentive rule (Supplementary S8).

Usage: python incentive_validation.py --data ../data/v2 --out ../results
The coded sample is provided as results/incentive_validation_coded.csv.
"""
import argparse, os
import pandas as pd
from attention_sources import load, INFOFI


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data', default='../data/v2'); ap.add_argument('--out', default='../results')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t = load(a.data)
    h = t[(~t.automated_account) & (t.ms.map(len) > 0)].copy()
    h['incentivized'] = h.ms.map(lambda m: bool(m & INFOFI))
    s = pd.concat([h[(h.community == c) & (h.incentivized == i)].sample(50, random_state=20261122)
                   for c in ('NFT', 'DeFi') for i in (True, False)]).reset_index(drop=True)
    s.insert(0, 'sample_id', range(1, len(s) + 1))
    s[['sample_id', 'community', 'incentivized', 'mentions', 'text']].to_csv(f'{a.out}/incentive_validation_sample.csv', index=False)


if __name__ == '__main__':
    main()
