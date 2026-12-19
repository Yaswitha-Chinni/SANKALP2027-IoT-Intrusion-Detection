"""Stream CICIoT2023 per-capture CSVs from the zip and keep an order-preserving
systematic subsample (<= CAP rows per file). Raw data is never extracted to disk."""
import sys, re, zipfile, time
import numpy as np, pandas as pd

ZIP = sys.argv[1]; START = int(sys.argv[2]); END = int(sys.argv[3])
OUT = sys.argv[4]; CAP = int(sys.argv[5]) if len(sys.argv) > 5 else 4000

CAT = {  # 8-class taxonomy from the CICIoT2023 paper
 'Benign_Final':'Benign','Backdoor_Malware':'Web','BrowserHijacking':'Web','CommandInjection':'Web',
 'SqlInjection':'Web','Uploading_Attack':'Web','XSS':'Web','DictionaryBruteForce':'BruteForce',
 'DNS_Spoofing':'Spoofing','MITM-ArpSpoofing':'Spoofing','VulnerabilityScan':'Recon'}
def category(folder):
    if folder in CAT: return CAT[folder]
    if folder.startswith('DDoS'): return 'DDoS'
    if folder.startswith('DoS'): return 'DoS'
    if folder.startswith('Mirai'): return 'Mirai'
    if folder.startswith('Recon'): return 'Recon'
    raise ValueError(folder)

zf = zipfile.ZipFile(ZIP)
names = sorted(n for n in zf.namelist() if n.endswith('.csv'))
t0 = time.time()
for i, n in enumerate(names[START:END], START):
    folder = n.split('/')[1]
    m = re.search(r'(\d+)\.pcap\.csv$', n.split('/')[-1])
    seg = int(m.group(1)) if m else 0
    with zf.open(n) as f:
        df = pd.read_csv(f)
    L = len(df)
    idx = np.arange(L) if L <= CAP else np.unique(np.linspace(0, L-1, CAP).astype(int))
    s = df.iloc[idx].copy()
    s['row_in_file'] = idx; s['file_len'] = L
    s['file'] = n.split('/')[-1]; s['seg'] = seg
    s['folder'] = folder; s['attack'] = folder; s['cat'] = category(folder)
    s.to_pickle(f'{OUT}/f{i:03d}.pkl')
    print(i, n.split('/')[-1], L, len(s), f'{time.time()-t0:.0f}s', flush=True)
