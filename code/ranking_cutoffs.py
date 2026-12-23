"""Rankings by all vs organic attention at several cut-offs (Supplementary Table S11) and the operations
behind accounts that fall (Supplementary Table S9).

Usage: python ranking_cutoffs.py --data ../data/v2 --out ../results
Mention-reward platforms are excluded from both rankings.
"""
import argparse, collections, os
import pandas as pd
from attention_sources import load, INFOFI

CUTOFFS = (10, 50, 100)


def counts(s):
    raw, org, aut = collections.Counter(), collections.Counter(), collections.Counter()
    authors = collections.defaultdict(collections.Counter)
    for m, au, u in zip(s.ms, s.automated_account, s.user):
        for h in m:
            raw[h] += 1; authors[h][u] += 1
            if au: aut[h] += 1
            elif not (h in INFOFI or (m - {h}) & INFOFI): org[h] += 1
    return raw, org, aut, authors


def core(authors, h):
    tot, acc, cs = sum(authors[h].values()), 0, set()
    for u, n in authors[h].most_common():
        cs.add(u); acc += n
        if acc >= 0.8 * tot: break
    return cs


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data', default='../data/v2'); ap.add_argument('--out', default='../results')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t = load(a.data)
    rows, ops = [], []
    for c in ('NFT', 'DeFi'):
        raw, org, aut, authors = counts(t[t.community == c])
        r = [h for h, _ in raw.most_common() if h not in INFOFI]
        o = [h for h, _ in org.most_common() if h not in INFOFI]
        pos = {h: i + 1 for i, h in enumerate(o)}
        for k in CUTOFFS:
            top_o = set(o[:k]); leave = [h for h in r[:k] if h not in top_o]
            far = [h for h in leave if pos.get(h, 10**9) > 2 * k]
            rho = pd.Series([raw[h] for h in r[:k]]).rank().corr(pd.Series([org[h] for h in r[:k]]).rank())
            rows.append(dict(community=c, k=k, leave=len(leave), fall_below_2k=len(far), spearman=round(rho, 3)))
        fell = [h for h in r[:100] if pos.get(h, 10**9) > 200]
        cores = {h: core(authors, h) for h in fell}; groups = []
        for h in fell:
            for g in groups:
                if any(len(cores[h] & cores[x]) / min(len(cores[h]), len(cores[x])) >= 0.5 for x in g): g.append(h); break
            else: groups.append([h])
        for g in groups:
            n = sum(raw[h] for h in g)
            ops.append(dict(community=c, accounts=len(g), members=';'.join(g), tweets=n,
                            automated_pct=round(sum(aut[h] for h in g) / n * 100),
                            core_authors=len(set().union(*[cores[h] for h in g]))))
    pd.DataFrame(rows).to_csv(f'{a.out}/ranking_cutoffs.csv', index=False)
    pd.DataFrame(ops).to_csv(f'{a.out}/ranking_operations.csv', index=False)
    print(pd.DataFrame(rows).to_string(index=False)); print(pd.DataFrame(ops).drop(columns='members').to_string(index=False))


if __name__ == '__main__':
    main()
