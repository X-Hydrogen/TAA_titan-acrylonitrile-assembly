"""Analyze signed pair angles at release and 10 ns; validate against per-cell tables."""
import csv
from pathlib import Path
import numpy as np
from collections import defaultdict

base=Path(__file__).resolve().parent
out=Path('results')
out.mkdir(exist_ok=True)
features=np.load(out/'native_features.npz')
reference=list(csv.DictReader(open(base.parent/'source_data/fig4_orientation.csv')))
i,j=np.triu_indices(128,1)
cells=sorted({key.split('_')[0] for key in features})
assert len(cells)==24
rows=[]; bins=[]; matched=[]

def get_frame(prefix):
    com=features[prefix+'_com']; axis=features[prefix+'_axis']; box=features[prefix+'_box']
    delta=com[i]-com[j]
    distance=np.linalg.norm(delta-np.rint(delta/box)*box,axis=1)
    cos=(axis[i]*axis[j]).sum(axis=1)
    anti=(cos<-.5).astype(float)
    # Enumerating unordered distinct candidate pairs gives the same reference as
    # uniform permutations without replacement within height strata.
    labels=np.floor(com[:,2]/4).astype(int)
    pair_labels=np.sort(np.stack([labels[i],labels[j]],axis=-1),axis=1)
    _,group=np.unique(pair_labels,axis=0,return_inverse=True)
    group=group.ravel()
    expected=(np.bincount(group,weights=anti)/np.bincount(group))[group]
    return distance,cos,anti,expected

def verify(cell,ps,d,anti,expected):
    for lo,hi in ((0,4),(4,5.5)):
        old,=[r for r in reference if r['cell']==cell and int(r['time_ps'])==ps and float(r['shell_lower_A'])==lo and r['time_kind']=='snapshot_single_frame']
        mask=(d>=lo)&(d<hi)
        assert mask.sum()==int(old['pair_observations'])
        assert abs(anti[mask].mean()-float(old['observed_antiparallel']))<1e-10
        assert abs(expected[mask].mean()-float(old['permutation_reference']))<1e-10

def write(name,records):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=records[0]); w.writeheader(); w.writerows(records)

for cell in cells:
    a=cell+'_1'; b=cell+'_100'
    assert np.array_equal(features[a+'_mid'],features[b+'_mid'])
    d0,c0,a0,e0=get_frame(a)
    d1,c1,a1,e1=get_frame(b)
    verify(cell,0,d0,a0,e0); verify(cell,10000,d1,a1,e1)
    was_close=d0<5.5
    for lo,hi in [(0,4),(4,5.5)]:
        eligible=(d1>=lo)&(d1<hi)
        bydist=np.floor(d1/.25).astype(int)
        support=[]
        for k in np.unique(bydist[eligible]):
            groups=[eligible&(bydist==k)&(was_close==x) for x in (False,True)]
            for old,m in zip((0,1),groups):
                bins.append(dict(cell=cell,shell_lower=lo,bin_lower=k*.25,initial_contact=old,n=int(m.sum()),
                                 n_antiparallel=int(a1[m].sum()),reference_sum=e1[m].sum(),initial_cos_sum=c0[m].sum(),late_cos_sum=c1[m].sum()))
            if all(m.any() for m in groups):
                support.append((min(m.sum() for m in groups),groups))
        for n,old in enumerate((False,True)):
            m=eligible&(was_close==old)
            obs=a1[m].mean(); exp=e1[m].mean()
            corr=np.corrcoef(c0[m],c1[m])[0,1] if m.sum()>2 else np.nan
            rows.append(dict(cell=cell,shell_lower=lo,initial_contact=int(old),count=m.sum(),observed_pct=100*obs,reference_pct=100*exp,excess_pp=100*(obs-exp),release_late_signed_cos_corr=corr))
            if not support: continue
            counts=sum(int(g[n].sum()) for _,g in support)
            weights=[w for w,_ in support]
            vals=np.array([[(v[g[n]]).mean() for v in (a1,e1)] for _,g in support])
            p,q=np.average(vals,weights=weights,axis=0)
            matched.append(dict(cell=cell,shell_lower=lo,initial_contact=int(old),total_count=m.sum(),common_count=counts,
                                coverage_pct=100*counts/m.sum(),shared_bins=len(support),weight_sum=sum(weights),
                                observed_pct=100*p,reference_pct=100*q,excess_pp=100*(p-q)))
write('initial_contact_cell.csv',rows);write('initial_contact_bins.csv',bins);write('initial_contact_matched.csv',matched)
for table in [rows,matched]:
    for lo in (0,4):
        for old in (False,True):
            group=[r for r in table if r['shell_lower']==lo and r['initial_contact']==old]
            for name in ['count','excess_pp','coverage_pct','release_late_signed_cos_corr']:
                if name not in group[0]: continue
                val=np.array([r[name] for r in group]); print(lo,old,name,len(val),val.min(),val.mean(),val.max(),float(np.std(val,ddof=1)),(val>0).sum())
# More restrictive common support to examine the influence of one-pair bins.
grouped=defaultdict(dict)
for b in bins: grouped[b['cell'],b['shell_lower'],b['bin_lower']][b['initial_contact']]=b
sensitive=[]
for cell in cells:
    for lo in (0,4):
        shared=[list(g.values()) for (c,s,_),g in grouped.items() if c==cell and s==lo and min(x['n'] for x in g.values())>=3]
        if not shared: continue
        w=[min(x['n'] for x in g) for g in shared]
        for old in [0,1]:
            sub=[next(x for x in g if x['initial_contact']==old) for g in shared]
            ex=np.average([(x['n_antiparallel']-x['reference_sum'])/x['n'] for x in sub],weights=w)
            sensitive.append(dict(cell=cell,shell_lower=lo,initial_contact=old,count=sum(x['n'] for x in sub),excess_pp=100*ex))
write('initial_contact_sensitivity.csv',sensitive)
