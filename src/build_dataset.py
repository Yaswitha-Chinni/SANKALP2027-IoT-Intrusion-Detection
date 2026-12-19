"""Build the experiment table: per-attack-type order-preserving cap, NaN->0, and the
chronological / segment-held-out split labels. Random splits are made at run time."""
import glob, numpy as np, pandas as pd
CAP_ATTACK, CAP_BENIGN = 6000, 36000
df = pd.concat([pd.read_pickle(f) for f in sorted(glob.glob('data/sample/*.pkl'))], ignore_index=True)
META = ['row_in_file','file_len','file','seg','folder','attack','cat']
FEATS = [c for c in df.columns if c not in META]
df[FEATS] = df[FEATS].fillna(0.0)
parts = []
for a, g in df.groupby('attack', sort=False):
    g = g.sort_values(['seg','row_in_file'], kind='stable')
    cap = CAP_BENIGN if a == 'Benign_Final' else CAP_ATTACK
    if len(g) > cap: g = g.iloc[np.unique(np.linspace(0, len(g)-1, cap).astype(int))]
    g = g.copy(); n = len(g)
    r = np.arange(n) / n
    g['split_T'] = np.where(r < .70, 'train', np.where(r < .85, 'val', 'test'))      # chronological within capture
    segs = sorted(g.seg.unique()); ns = len(segs)
    if ns >= 3:                                                                       # whole capture segments held out
        nt = max(1, int(round(.70*ns))); nv = max(1, int(round(.15*ns)))
        while nt + nv >= ns: nt -= 1
        m = {s: ('train' if i < nt else 'val' if i < nt+nv else 'test') for i, s in enumerate(segs)}
        g['split_S'] = g.seg.map(m)
    else:
        g['split_S'] = g['split_T']
    parts.append(g)
exp = pd.concat(parts, ignore_index=True)
exp['y'] = exp['cat']; exp['is_attack'] = (exp['cat'] != 'Benign').astype(int)
exp.to_pickle('data/exp.pkl')
open('data/features.txt','w').write('\n'.join(FEATS))
print(exp.shape, len(FEATS), 'features')
print(exp.cat.value_counts().to_string())
print('attack types:', exp.attack.nunique())
for s in ['split_T','split_S']:
    print(s, exp[s].value_counts().to_dict())
    print(pd.crosstab(exp.cat, exp[s]).to_string())
dup = exp.duplicated(subset=FEATS, keep='first')
print('exact duplicate feature rows:', int(dup.sum()), f'({100*dup.mean():.1f}%)')
cross = exp.groupby(FEATS).y.nunique(); print('feature vectors with >1 label:', int((cross>1).sum()))
