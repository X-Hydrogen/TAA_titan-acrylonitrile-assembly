"""Reduce the native release and 10 ns frames after analyze_trajectories.py."""
import gzip, sys, hashlib, io, json
from pathlib import Path
import numpy as np

def section(text, name):
    rows=text.split('\n'+name,1)[1].split('\n',1)[1].strip().split('\n\n')[0]
    return [r.split('#')[0].split() for r in rows.splitlines()]

payload={}
root=Path(__file__).resolve().parent.parent
for rec in json.load(open('results/windows/SOURCE_MANIFEST.json')):
    blk=rec['block']
    if blk not in [1,100]: continue
    p=root/rec['path']; top=(root/rec['topology_path']).read_bytes()
    assert hashlib.sha256(top).hexdigest()==rec['topology_sha256']
    compressed=p.read_bytes()
    assert hashlib.sha256(compressed).hexdigest()==rec['sha256']
    with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as f:
        if blk==1:
            lines=[f.readline() for _ in range(4)]
            lines.extend(f.readline() for _ in range(int(lines[3])+5))
            data=b''.join(lines)
        else:
            data=f.read().rsplit(b'ITEM: TIMESTEP\n',1)[1]
            data=b'ITEM: TIMESTEP\n'+data
    l=data.splitlines()
    assert int(l[1])=={1:0,100:20_000_000}[blk] and l[8].split()[2:]==b'id mol type x y z ix iy iz'.split()
    bounds=np.array([s.split() for s in l[5:8]],float); box=np.diff(bounds).ravel()
    a=np.fromstring(b' '.join(l[9:]),sep=' ').reshape(-1,9)
    a=a[a[:,0].argsort()]
    text=top.decode()
    atom=np.array([r[:7] for r in section(text,'Atoms')],float)
    atom=atom[atom[:,0].argsort()]
    assert np.array_equal(a[:,:3],atom[:,:3])
    mass={int(r[0]):float(r[1]) for r in section(text,'Masses')}
    m=a[:,1].astype(int)-1
    assert (np.diff(m)>=0).all()
    ids,i0=np.unique(m,return_index=True)
    assert np.array_equal(ids,np.arange(len(ids)))
    typ=a[:,2].astype(int)
    an=np.minimum.reduceat(typ,i0)==5
    assert an.sum()==128
    xyz=a[:,3:6].copy()
    xyz-=np.rint((xyz-xyz[i0[m]])/box)*box
    w=np.array([mass[i] for i in typ]); mw=np.bincount(m,weights=w)
    com=np.add.reduceat(xyz*w[:,None],i0,axis=0)/mw[:,None]
    solvent=~an
    theta=2*np.pi*(com[solvent,2]-bounds[2,0])/box[2]
    zref=bounds[2,0]+np.angle(np.sum(mw[solvent]*np.exp(1j*theta)))*box[2]/(2*np.pi)
    com[:,2]-=zref; com[:,2]-=np.rint(com[:,2]/box[2])*box[2]
    u=xyz[typ==5]-xyz[typ==6]
    assert np.array_equal(m[typ==5],ids[an]) and np.array_equal(m[typ==6],ids[an])
    u/=np.linalg.norm(u,axis=1)[:,None]
    prefix=rec['cell']+'_'+str(blk)
    for k,v in dict(box=box,mid=ids[an]+1,com=com[an],axis=u).items(): payload[prefix+'_'+k]=v
    print(prefix,file=sys.stderr,flush=True)
np.savez_compressed('results/native_features.npz',**payload)
