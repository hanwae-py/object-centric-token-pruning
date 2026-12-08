import json,glob,random
from math import comb
def load(pat):
    d={}
    for f in glob.glob(pat,recursive=True):
        j=json.load(open(f))
        for e in j['episodes']: d[(j['suite'],j['task_id'],e['init_id'])]=bool(e['success'])
    return d
def mcnemar(b,c):
    n=b+c; k=min(b,c); return min(1,2*sum(comb(n,i) for i in range(k+1))/2**n)
def analyse(name,o,a,B=20000):
    keys=sorted(set(o)&set(a)); tasks=sorted({k[:2] for k in keys})
    by={t:[k for k in keys if k[:2]==t] for t in tasks}
    diff={t:(sum(o[k] for k in by[t])-sum(a[k] for k in by[t])) for t in tasks}
    n=len(keys); d0=sum(diff.values())/n*100
    b=sum(o[k] and not a[k] for k in keys); c=sum(a[k] and not o[k] for k in keys)
    rng=random.Random(0); ds=[]
    suites=sorted({t[0] for t in tasks})
    for _ in range(B):   # resample tasks with replacement within each suite (task-level clusters)
        tot=0;cnt=0
        for s in suites:
            ts=[t for t in tasks if t[0]==s]
            for _ in ts:
                t=rng.choice(ts); tot+=diff[t]; cnt+=len(by[t])
        ds.append(tot/cnt*100)
    ds.sort(); lo,hi=ds[int(.025*B)],ds[int(.975*B)]
    print(f'{name}: n={n} ours={sum(o[k] for k in keys)} adp={sum(a[k] for k in keys)} diff={d0:+.2f} pts  task-bootstrap 95% CI [{lo:+.2f}, {hi:+.2f}]  McNemar {b}/{c} p={mcnemar(b,c):.2f}')
R='libero_final_5methods_20261201/raw/'
analyse('S/O/G capped',load(R+'dual30_fixed_hybrid_capped/**/task_*.json'),load(R+'adp_capped/**/task_*.json'))
analyse('S/O/G uncapped',load(R+'dual30_fixed_hybrid_uncapped/**/task_*.json'),load(R+'adp_uncapped/**/task_*.json'))
L='libero_final_5methods_20261201/long_table1_20261203/raw/'
analyse('Long capped',load('long_sequential_mlp_20261207/raw/**/task_*.json'),load(L+'adp_capped/**/task_*.json'))
analyse('Long uncapped',load('long_sequential_mlp_20261207/raw_uncapped/**/task_*.json'),load(L+'adp_uncapped/**/task_*.json'))
S='libero_final_5methods_20261201/shared_dual30_20261202/raw/'
import os; print(os.listdir(S) if os.path.isdir(S) else 'no shared raw')
analyse('Shared capped',load(S+'dual30_fixed_hybrid_capped/**/task_*.json'),load(S+'adp_capped/**/task_*.json'))
