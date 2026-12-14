"""LAMMPS full-style topology, periodic reconstruction and compressed dump reader."""
from pathlib import Path
import gzip, hashlib
import numpy as np

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def section(lines,name):
    i=next(i for i,l in enumerate(lines) if l.split('#')[0].strip()==name)+1
    while not lines[i].strip():i+=1
    out=[]
    while i<len(lines):
        row=lines[i].split('#')[0].split()
        if not row or not row[0].isdigit():break
        out.append(row);i+=1
    return out

def frames(path,n):
    with gzip.open(path,'rt') as f:
        while True:
            line=f.readline()
            if not line:return
            assert line.strip()=='ITEM: TIMESTEP'
            step=int(f.readline());assert f.readline().strip()=='ITEM: NUMBER OF ATOMS'
            assert int(f.readline())==n
            assert f.readline().split()[-3:]==['pp','pp','pp']
            box=np.array([f.readline().split()[:2] for _ in range(3)],float)
            assert f.readline().split()[2:]==['id','mol','type','x','y','z','ix','iy','iz']
            a=np.fromstring(''.join(f.readline() for _ in range(n)),sep=' ').reshape(n,9)
            a=a[np.argsort(a[:,0])];assert np.array_equal(a[:,0],np.arange(1,n+1))
            yield step,box,a

def topology(path):
    lines=path.read_text().splitlines()
    a=np.array([r[:7] for r in section(lines,'Atoms')],float);a=a[np.argsort(a[:,0])]
    masses={int(r[0]):float(r[1]) for r in section(lines,'Masses')}
    g=a[:,1].astype(int)-1;mid,start=np.unique(g,return_index=True)
    assert np.array_equal(mid,np.arange(len(mid))) and np.all(np.diff(g)>=0)
    w=np.array([masses[int(t)] for t in a[:,2]]);mw=np.bincount(g,weights=w)
    species=np.minimum.reduceat(a[:,2].astype(int),start)
    el=['N' if int(t)==5 else ('H' if int(t) in (2,4,9) else 'C') for t in a[:,2]]
    bonds=np.array([r[:4] for r in section(lines,'Bonds')],int)
    return a,g,start,w,mw,species,el,bonds

def coordinates(frame,box,g,start,w,mw):
    L=np.diff(box,axis=1).ravel();pos=frame[:,3:6]
    d=pos-pos[start[g]];d-=np.rint(d/L)*L
    xyz=pos[start[g]]+d
    com=np.stack([np.bincount(g,weights=w*xyz[:,j])/mw for j in range(3)],axis=1)
    return xyz,com,L
