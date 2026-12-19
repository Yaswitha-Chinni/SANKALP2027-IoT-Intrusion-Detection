"""Safety gate: score = 1 - P(Benign). allow if score < t_lo, auto-block if score >= t_hi, else human review.
t_hi: smallest threshold whose auto-block precision on VAL >= 0.99.  t_lo: largest threshold such that <=1% of VAL attacks are allowed."""
import numpy as np, json, glob
def gate_thresholds(p, y, ben, prec=.99, miss=.01):
    s = 1 - p[:, ben]; att = y != ben; grid = np.unique(np.quantile(s, np.linspace(0, 1, 2001)))
    hi = next((t for t in grid if att[s >= t].mean() >= prec and (s >= t).sum() > 0), 1.01)
    lo = max([t for t in grid if (att & (s < t)).sum() / att.sum() <= miss] + [0.0])
    return lo, min(hi, 1.01) if hi >= lo else lo
def apply(p, y, ben, lo, hi):
    s = 1 - p[:, ben]; att = y != ben; blk = s >= hi; alw = s < lo; rev = ~blk & ~alw
    return dict(auto_block=float(blk.mean()), review=float(rev.mean()), allow=float(alw.mean()),
                block_precision=float(att[blk].mean()) if blk.any() else float('nan'),
                false_block_rate=float((blk & ~att).sum() / (~att).sum()),       # benign flows auto-blocked
                missed_attack_rate=float((alw & att).sum() / att.sum()))          # attacks silently allowed
def load(tag):
    z = np.load(f'results/runs/{tag}.npz', allow_pickle=True); return z['val_p'], z['val_y'], z['test_p'], z['test_y'], list(z['classes'])
res = {}
for name, tags in {'P (random val, past only)': [f'HGB_P_{s}' for s in range(3)], 'T (chronological val)': ['HGB_T_0']}.items():
    rows = []
    for t in tags:
        vp, vy, tp, ty, cl = load(t); ben = cl.index('Benign')
        lo, hi = gate_thresholds(vp, vy, ben)
        rows.append({'val': apply(vp, vy, ben, lo, hi), 'test': apply(tp, ty, ben, lo, hi), 'lo': float(lo), 'hi': float(hi)})
    res[name] = rows
json.dump(res, open('results/gate.json', 'w'), indent=1)
for k, rows in res.items():
    print(k)
    for m in ['val', 'test']:
        print('  ', m, {q: round(float(np.mean([r[m][q] for r in rows])), 4) for q in rows[0][m]})
    print('   thresholds', [(round(r['lo'], 3), round(r['hi'], 3)) for r in rows])
