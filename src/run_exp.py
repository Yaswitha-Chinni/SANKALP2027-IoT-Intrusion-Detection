"""Train a model under one evaluation protocol and save metrics + val/test probabilities.
usage: run_exp.py MODEL PROTO SEED [dedup]   MODEL in LR|RF|HGB   PROTO in R|T|S"""
import sys, json, os, time, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import f1_score, accuracy_score, recall_score
model, proto, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]); dedup = len(sys.argv) > 4 and sys.argv[4] == 'dedup'
FEATS = open('data/features.txt').read().split('\n')
df = pd.read_pickle('data/exp.pkl')
if dedup: df = df.drop_duplicates(subset=FEATS, keep='first').reset_index(drop=True)
if proto == 'R':   # stratified by attack type so every type appears in each split (same as T/S)
    tr, tmp = train_test_split(df.index, test_size=.30, stratify=df.attack, random_state=seed)
    va, te = train_test_split(tmp, test_size=.50, stratify=df.attack[tmp], random_state=seed)
    split = pd.Series('train', index=df.index); split[va] = 'val'; split[te] = 'test'
elif proto == 'P':   # past-only pool, random train/val inside it; test = chronologically last 15% (same block as T)
    pool = df.index[df.split_T != 'test']
    tr, va = train_test_split(pool, test_size=.176, stratify=df.attack[pool], random_state=seed)
    split = pd.Series('test', index=df.index); split[tr] = 'train'; split[va] = 'val'
else:
    split = df['split_' + proto]
X = df[FEATS].values.astype(np.float64); y = df.y.values
_fin = np.isfinite(X); X[~_fin] = np.nan
X = np.where(_fin, X, np.nanmax(X, axis=0, keepdims=True))   # +-inf (12 cells, all in Rate) -> column max
classes = sorted(set(y)); yi = np.array([classes.index(c) for c in y])
m = {k: (split == k).values for k in ['train', 'val', 'test']}
if model == 'LR':
    sl = lambda a: np.sign(a) * np.log1p(np.abs(a))
    sc = StandardScaler().fit(sl(X[m['train']])); Xs = sc.transform(sl(X))
    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=seed)
    Xf = Xs
elif model == 'RF':
    clf = RandomForestClassifier(n_estimators=60, n_jobs=1, random_state=seed, min_samples_leaf=1); Xf = X
else:
    clf = HistGradientBoostingClassifier(max_iter=100, learning_rate=.1, random_state=seed, early_stopping=False); Xf = X
t0 = time.time(); clf.fit(Xf[m['train']], yi[m['train']]); fit_s = time.time() - t0
out = {'model': model, 'proto': proto, 'seed': seed, 'dedup': dedup, 'fit_s': round(fit_s, 1),
       'n_train': int(m['train'].sum()), 'n_val': int(m['val'].sum()), 'n_test': int(m['test'].sum())}
P = {k: clf.predict_proba(Xf[m[k]]) for k in ['val', 'test']}
for k in ['val', 'test']:
    pr = P[k].argmax(1); yt = yi[m[k]]
    out[k] = {'macro_f1': f1_score(yt, pr, average='macro'), 'acc': accuracy_score(yt, pr),
              'per_class_recall': dict(zip(classes, recall_score(yt, pr, average=None, labels=range(len(classes)), zero_division=0).round(4).tolist()))}
    ben = classes.index('Benign'); ya = yt != ben; pa = pr != ben
    out[k]['attack_recall'] = float((pa & ya).sum() / ya.sum()); out[k]['benign_recall'] = float((~pa & ~ya).sum() / (~ya).sum())
# bootstrap CI of test macro-F1
rng = np.random.default_rng(0); yt = yi[m['test']]; pr = P['test'].argmax(1); bs = []
for _ in range(100):
    ii = rng.integers(0, len(yt), len(yt)); bs.append(f1_score(yt[ii], pr[ii], average='macro'))
out['test']['macro_f1_ci'] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
# per attack type recall (test)
at = df.attack.values[m['test']]; pc = {}
for a in np.unique(at):
    s = at == a; pc[a] = float((pr[s] == yt[s]).mean())
out['test']['per_attack_recall'] = pc
tag = f"{model}_{proto}_{seed}{'_dedup' if dedup else ''}"
os.makedirs('results/runs', exist_ok=True)
json.dump(out, open(f'results/runs/{tag}.json', 'w'), indent=1)
np.savez_compressed(f'results/runs/{tag}.npz', val_p=P['val'], test_p=P['test'], val_y=yi[m['val']], test_y=yt, classes=np.array(classes))
print(tag, f"test macroF1={out['test']['macro_f1']:.4f} acc={out['test']['acc']:.4f} fit={fit_s:.0f}s", flush=True)
