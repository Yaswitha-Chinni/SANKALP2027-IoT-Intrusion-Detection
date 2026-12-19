import json, glob, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
runs = [json.load(open(f)) for f in glob.glob('results/runs/*.json')]
rows = [dict(model=r['model'], proto=r['proto'], seed=r['seed'], dedup=r['dedup'], f1=r['test']['macro_f1'], acc=r['test']['acc'],
             atk_rec=r['test']['attack_recall'], ben_rec=r['test']['benign_recall'], ci_lo=r['test']['macro_f1_ci'][0], ci_hi=r['test']['macro_f1_ci'][1]) for r in runs]
d = pd.DataFrame(rows); main = d[~d.dedup]
g = main.groupby(['model','proto']).agg(f1=('f1','mean'), f1_sd=('f1','std'), acc=('acc','mean'), atk=('atk_rec','mean'), ben=('ben_rec','mean'), ci_lo=('ci_lo','mean'), ci_hi=('ci_hi','mean'), n=('f1','size')).round(4)
g.to_csv('results/main_results.csv'); print(g.to_string())
print('\nGAPS (macro-F1, random minus protocol):')
for m in ['LR','RF','HGB']:
    R = g.loc[(m,'R'),'f1']; print(m, {p: round(R - g.loc[(m,p),'f1'], 4) for p in ['T','S']}, 'R_sd=', g.loc[(m,'R'),'f1_sd'])
print('\nDEDUP ablation (HGB seed0):'); print(d[(d.model=='HGB')&(d.seed==0)&(d.proto.isin(['R','T','S']))].sort_values(['proto','dedup'])[['proto','dedup','f1','acc']].round(4).to_string(index=False))
# per-attack-type recall: R vs T (HGB)
r = {s: json.load(open(f'results/runs/HGB_R_{s}.json'))['test']['per_attack_recall'] for s in range(3)}
Rm = pd.DataFrame(r).mean(1); T = pd.Series(json.load(open('results/runs/HGB_T_0.json'))['test']['per_attack_recall']); S = pd.Series(json.load(open('results/runs/HGB_S_0.json'))['test']['per_attack_recall'])
pa = pd.DataFrame({'R': Rm, 'T': T, 'S': S}); pa['drop_T'] = pa.R - pa['T']; pa = pa.sort_values('drop_T', ascending=False); pa.round(3).to_csv('results/per_attack_recall_HGB.csv')
print('\nTop per-attack-type drops R->T (class-level recall):'); print(pa.head(10).round(3).to_string())
print('types with drop>0.15:', int((pa.drop_T>.15).sum()), 'of', len(pa), '| types improved:', int((pa.drop_T<0).sum()))
# category-level recall R vs T
rc = pd.DataFrame({'R': pd.DataFrame({s: json.load(open(f'results/runs/HGB_R_{s}.json'))['test']['per_class_recall'] for s in range(3)}).mean(1), 'T': pd.Series(json.load(open('results/runs/HGB_T_0.json'))['test']['per_class_recall'])}); print('\nper-category recall:'); print(rc.round(3).to_string())
rc.round(4).to_csv('results/per_category_recall_HGB.csv')
# figures
fig, ax = plt.subplots(figsize=(3.4, 2.4)); w = .26; x = np.arange(3)
for i, (p, lab, c) in enumerate([('R', 'Random', '#4c72b0'), ('S', 'Segment-held-out', '#dd8452'), ('T', 'Chronological', '#55a868')]):
    ax.bar(x + (i-1)*w, [g.loc[(m,p),'f1'] for m in ['LR','RF','HGB']], w, yerr=[ (g.loc[(m,p),'f1_sd'] if p=='R' else 0) for m in ['LR','RF','HGB']], label=lab, color=c, capsize=2)
ax.set_xticks(x); ax.set_xticklabels(['LR','RF','HGB']); ax.set_ylabel('Macro-F1 (8-class)'); ax.set_ylim(.55,.8); ax.legend(fontsize=6, loc='upper left'); ax.tick_params(labelsize=7); ax.yaxis.label.set_size(7)
plt.tight_layout(); plt.savefig('results/fig_protocols.pdf'); plt.savefig('results/fig_protocols.png', dpi=200)
top = pa.head(12).iloc[::-1]; fig, ax = plt.subplots(figsize=(3.4, 3.1)); y = np.arange(len(top))
ax.hlines(y, top['T'], top['R'], color='#999'); ax.scatter(top['R'], y, c='#4c72b0', s=14, label='Random', zorder=3); ax.scatter(top['T'], y, c='#55a868', s=14, label='Chronological', zorder=3)
ax.set_yticks(y); ax.set_yticklabels([t.replace('_',' ') for t in top.index], fontsize=5.5); ax.set_xlabel('Per-type recall (HGB)', fontsize=7); ax.tick_params(axis='x', labelsize=7); ax.legend(fontsize=6)
plt.tight_layout(); plt.savefig('results/fig_pertype.pdf'); plt.savefig('results/fig_pertype.png', dpi=200)
