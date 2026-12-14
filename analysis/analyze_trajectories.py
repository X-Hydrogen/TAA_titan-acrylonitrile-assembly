"""Read-only mechanistic reduction of the completed 24 x 10 ns campaign.

All uncertainty belongs to independently prepared cells. Conditional permutation
references are geometrical/statistical controls, not simulated reference fluids.
"""
from pathlib import Path
import argparse, csv, hashlib, importlib.util, json, time
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
V = ROOT / 'trajectories'
I = V
SHELLS=[(0.,4.),(4.,5.5),(5.5,7.5),(7.5,10.),(10.,14.)]
CBINS=np.linspace(-1,1,21)

def dumpcsv(p,rows):
    if not rows:return
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def mir(x,L):return x-np.rint(x/L)*L

def center(mol,sp,mw,box,L):
    theta=2*np.pi*(mol[sp!=5,2]-box[2,0])/L[2]
    return box[2,0]+np.arctan2(np.sum(mw[sp!=5]*np.sin(theta)),np.sum(mw[sp!=5]*np.cos(theta)))*L[2]/(2*np.pi)

def pair_ref(axes,z,stratum_width=4.):
    """Exact expectation for axis permutations within local-z strata.

    Strata use floor(z/width), anchored at solventcenter zero, at each frame.
    Sampling without replacement inside a stratum. Singleton strata retain their
    only axis; a pair in a singleton self-stratum cannot occur.
    """
    strata=np.floor(z/stratum_width).astype(int)
    keys,labels=np.unique(strata,return_inverse=True);k=len(keys);n=np.bincount(labels)
    cod=labels[:,None]*k+labels[None,:]
    co=np.clip(axes@axes.T,-1.,1.)
    off=~np.eye(len(z),dtype=bool)
    den=np.bincount(cod[off],minlength=k*k).reshape(k,k)
    result={}
    for name,values in [('P1',co),('P2',(3*co**2-1)/2),('anti',co<-.5)]:
        sums=np.bincount(cod[off],weights=values[off],minlength=k*k).reshape(k,k)
        result[name]=np.divide(sums,den,out=np.zeros_like(sums),where=den!=0)
    hists=[]
    for b in range(20):
        good=(co>=CBINS[b])&(co<CBINS[b+1] if b<19 else co<=CBINS[b+1])&off
        sums=np.bincount(cod[good],minlength=k*k).reshape(k,k)
        hists.append(np.divide(sums,den,out=np.zeros((k,k)),where=den!=0))
    result['hist']=np.stack(hists,axis=-1)
    assert np.allclose(result['hist'].sum(axis=-1)[den>0],1)
    result['labels']=labels;result['singleton_molecules']=int(n[n==1].sum())
    return result

def history(d,criterion,lag):
    if criterion=='sharp_5.5':h=d<5.5
    else:
        ron,roff={'hyst_5.25_5.75':(5.25,5.75),'hyst_5_6':(5.,6.)}[criterion]
        h=np.zeros(d.shape,dtype=bool);h[0]=d[0]<ron
        for t in range(1,len(h)):h[t]=(h[t-1]&(d[t]<roff))|(~h[t-1]&(d[t]<ron))
    origins=np.arange(0,len(h)-lag,10)
    start=h[origins];end=h[origins+lag];ret=start&end
    surv=start.copy();run=np.zeros(start.shape,int);maxrun=np.zeros_like(run)
    for dt in range(1,lag+1):
        this=h[origins+dt];surv&=this
        run=np.where(~this,run+1,0);maxrun=np.maximum(maxrun,run)
    den=int(start.sum());nr=int(ret.sum());ns=int(surv.sum())
    return h,dict(criterion=criterion,lag_ps=lag,n_origins=len(origins),D=den,NR=nr,NS=ns,
        R=nr/den,S=ns/den,returned_interrupted=int((ret&~surv).sum()),
        returned_gap_ge2=int((ret&(maxrun>=2)).sum()),returned_gap_ge3=int((ret&(maxrun>=3)).sum()))

def structure(d,z,faces):
    p,q=np.triu_indices(128,1);near=d<5.5
    parent=np.arange(128)
    def find(x):
        while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
        return x
    for a,b in zip(p[near],q[near]):
        a,b=find(a),find(b)
        if a!=b:parent[b]=a
    sizes=np.bincount([find(x) for x in range(128)])
    return dict(core_n=int(np.count_nonzero(abs(z)<5)),pairs_5p5=int(near.sum()),
        opposite_origin_pairs=int(np.count_nonzero(near&(faces[p]!=faces[q]))),
        opposite_origin_fraction=float(np.mean((faces[p]!=faces[q])[near])) if near.any() else 0,
        largest_component_n=int(sizes.max()),n_components=int(np.count_nonzero(sizes)),
        upper_origin_z_mean_A=float(np.mean(z[faces==1])),lower_origin_z_mean_A=float(np.mean(z[faces==-1])),
        absolute_face_mean_separation_A=float(abs(np.mean(z[faces==1])-np.mean(z[faces==-1]))),
        original_upper_below_center_n=int(np.count_nonzero((faces==1)&(z<0))),
        original_lower_above_center_n=int(np.count_nonzero((faces==-1)&(z>0))))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--helper',type=Path,default=ROOT/'analysis/frames.py')
    ap.add_argument('--limit-cells',type=int);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    spec=importlib.util.spec_from_file_location('native',args.helper);native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
    angular=[];histograms=[];solvation=[];spatial=[];histories=[];neighbors=[];frame_structure=[];sources=[];window_structure=[]
    p,q=np.triu_indices(128,1);ncell=0
    for design,base in [('M',V),('I',I)]:
      for code in (0,77,154,256):
       for rep in (1,2,3):
        name=f'{design}{code:03d}-{rep}';cell=base/name;topfile=ROOT/'structures'/name/'release.data'
        top=native.topology(topfile);a,g,start,w,mw,sp,els,bonds=top;an=np.flatnonzero(sp==5);so=np.flatnonzero(sp!=5)
        assert len(an)==128
        ni=np.array([np.flatnonzero((g==m)&(a[:,2]==5))[0] for m in an]);ci=np.array([np.flatnonzero((g==m)&(a[:,2]==6))[0] for m in an])
        meta=dict(cell=f'{design}{code:03d}-{rep}',family=design,nominal_code=code,replicate=rep,
                  actual_ethane_x=float(np.mean(sp[so]==3)))
        faces=None
        for block in (1,30,80,100):
            trj=cell/(f'trajectory_{block:03d}.lammpstrj.gz' if design=='M' else f'production_{block:03d}.lammpstrj.gz')
            source=dict(cell=meta['cell'],block=block,path=str(trj.relative_to(ROOT)),sha256=native.sha(trj),topology_path=str(topfile.relative_to(ROOT)),topology_sha256=native.sha(topfile))
            sources.append(source);frames=[]
            for step,box,frame in native.frames(trj,len(a)):
                if step%2000:continue
                if block==1 and step!=0:break
                if block==100 and step!=20000000:continue
                xyz,mol,L=native.coordinates(frame,box,g,start,w,mw)
                assert np.allclose(L,[32,32,160]) and np.array_equal(frame[:,1:3],a[:,1:3])
                z=mir(mol[:,2]-center(mol,sp,mw,box,L),L[2]);zan=z[an]
                delta=mir(mol[an[p]]-mol[an[q]],L);d=np.linalg.norm(delta,axis=-1)
                if block==1:
                    faces=np.where(zan>0,1,-1);assert np.count_nonzero(faces==1)==64
                st=structure(d,zan,faces);frame_structure.append(dict(**meta,time_ps=step//2000,**st))
                if block in (1,100):continue
                axis=xyz[ni]-xyz[ci];axis/=np.linalg.norm(axis,axis=-1)[:,None]
                frames.append((d,zan,mol,axis,z,L,st))
            if block in (1,100):continue
            assert len(frames)==101
            m=dict(**meta,window_end_ps=block*100)
            arr=np.stack([f[0] for f in frames]);nframes=len(frames)
            # Cell-window averages of pair statistics pool native frames only
            # inside this cell. Group mean/SD are formed across cells downstream.
            accum=[dict(n=0,P1=0.,P2=0.,anti=0.,nullP1=0.,nullP2=0.,nullanti=0.,hist=np.zeros(20),nullhist=np.zeros(20)) for _ in SHELLS]
            solacc={(r,depth):dict(AN_observations=0,solvent_neighbors=0,ethane_neighbors=0,expected_ethane_neighbors=0.,n_AN_with_solvent=0,per_AN_ethane_fraction_sum=0.,per_AN_expected_fraction_sum=0.) for r in (6.,8.) for depth in ('all','core','near','remote')}
            spacacc={r:[0,0.] for r in (4.,5.5,7.5,10.,14.)};singleton=0
            for d,zan,mol,axis,z,L,st in frames:
                co=np.clip(np.einsum('ij,ij->i',axis[p],axis[q]),-1,1);ref=pair_ref(axis,zan)
                si,sj=ref['labels'][p],ref['labels'][q];singleton+=ref['singleton_molecules']
                for ai,(lo,hi) in enumerate(SHELLS):
                    mask=(d>=lo)&(d<hi);rec=accum[ai];rec['n']+=int(mask.sum())
                    rec['P1']+=float(co[mask].sum());rec['P2']+=float(((3*co[mask]**2-1)/2).sum());rec['anti']+=int((co[mask]<-.5).sum())
                    rec['nullP1']+=float(ref['P1'][si[mask],sj[mask]].sum());rec['nullP2']+=float(ref['P2'][si[mask],sj[mask]].sum());rec['nullanti']+=float(ref['anti'][si[mask],sj[mask]].sum())
                    rec['hist']+=np.histogram(co[mask],CBINS)[0];rec['nullhist']+=ref['hist'][si[mask],sj[mask]].sum(axis=0)
                dz=mir(zan[p]-zan[q],L[2])
                for r in spacacc:
                    spacacc[r][0]+=int(np.count_nonzero(d<r))
                    spacacc[r][1]+=float(np.sum(np.pi*np.maximum(0,r*r-dz*dz)/(L[0]*L[1])))
                ds=np.linalg.norm(mir(mol[an,None,:]-mol[None,so,:],L),axis=-1)
                slabel=np.floor(z[so]/4).astype(int);sk,sv=np.unique(slabel,return_inverse=True)
                sn=np.bincount(sv);se=np.bincount(sv,weights=sp[so]==3);pe=se[sv]/sn[sv]
                for r in (6.,8.):
                    contact=ds<r;nc=contact.sum(axis=-1);ne=contact[:,sp[so]==3].sum(axis=-1);ex=contact@pe
                    for depth,sel in [('all',np.ones(128,bool)),('core',abs(zan)<5),('near',(abs(zan)>=5)&(abs(zan)<15)),('remote',abs(zan)>=15)]:
                        rec=solacc[(r,depth)];rec['AN_observations']+=int(sel.sum());rec['solvent_neighbors']+=int(nc[sel].sum());rec['ethane_neighbors']+=int(ne[sel].sum());rec['expected_ethane_neighbors']+=float(ex[sel].sum())
                        good=sel&(nc>0);rec['n_AN_with_solvent']+=int(good.sum());rec['per_AN_ethane_fraction_sum']+=float((ne[good]/nc[good]).sum());rec['per_AN_expected_fraction_sum']+=float((ex[good]/nc[good]).sum())
            for ai,(lo,hi) in enumerate(SHELLS):
                rec=accum[ai];n=rec['n']
                angular.append(dict(**m,r_lower_A=lo,r_upper_A=hi,pair_observations=n,
                    P1_sum=rec['P1'],P2_sum=rec['P2'],antiparallel_n=rec['anti'],
                    permutation_P1_sum=rec['nullP1'],permutation_P2_sum=rec['nullP2'],permutation_antiparallel_expected_n=rec['nullanti'],
                    P1=rec['P1']/n,P2=rec['P2']/n,antiparallel_fraction=rec['anti']/n,
                    permutation_P1=rec['nullP1']/n,permutation_P2=rec['nullP2']/n,permutation_antiparallel_fraction=rec['nullanti']/n,
                    excess_P1=(rec['P1']-rec['nullP1'])/n,excess_P2=(rec['P2']-rec['nullP2'])/n,
                    excess_antiparallel_fraction=(rec['anti']-rec['nullanti'])/n,
                    singleton_molecule_frame_count=singleton))
                for b in range(20):histograms.append(dict(**m,r_lower_A=lo,r_upper_A=hi,cos_lower=CBINS[b],cos_upper=CBINS[b+1],observed_n=int(rec['hist'][b]),permutation_expected_n=float(rec['nullhist'][b]),shell_total_n=n))
            for (r,depth),rec in solacc.items():
                n=rec['solvent_neighbors'];na=rec['n_AN_with_solvent']
                solvation.append(dict(**m,cutoff_A=r,AN_depth=depth,**rec,
                    local_ethane_fraction=rec['ethane_neighbors']/n if n else None,
                    conditioned_ethane_fraction=rec['expected_ethane_neighbors']/n if n else None,
                    conditional_ethane_excess=(rec['ethane_neighbors']-rec['expected_ethane_neighbors'])/n if n else None,
                    mean_per_AN_ethane_fraction=rec['per_AN_ethane_fraction_sum']/na if na else None,
                    mean_per_AN_expected_fraction=rec['per_AN_expected_fraction_sum']/na if na else None))
            for r,(observed,expected) in spacacc.items():spatial.append(dict(**m,cutoff_A=r,observed_pair_frame_count=observed,conditional_uniform_xy_expected=expected,ratio=observed/expected))
            for criterion in ('sharp_5.5','hyst_5.25_5.75','hyst_5_6'):
                for lag in (10,50):
                    h,rec=history(arr,criterion,lag);histories.append(dict(**m,**rec))
                    if criterion!='sharp_5.5':continue
                    adj=np.zeros((101,128,128),bool);adj[:,p,q]=h;adj[:,q,p]=h
                    origins=np.arange(0,101-lag,10);s=adj[origins];e=adj[origins+lag]
                    old=s.sum(axis=-1);end=e.sum(axis=-1);shared=(s&e).sum(axis=-1);new=end-shared;lost=old-shared
                    uni=old+end-shared;jaccard=np.divide(shared,uni,out=np.full(shared.shape,np.nan),where=uni>0)
                    neighbors.append(dict(**m,lag_ps=lag,molecule_origin_observations=128*len(origins),
                        with_new_neighbor_n=int((new>0).sum()),with_lost_neighbor_n=int((lost>0).sum()),
                        with_both_new_and_lost_n=int(((new>0)&(lost>0)).sum()),new_neighbors_sum=int(new.sum()),lost_neighbors_sum=int(lost.sum()),
                        new_neighbor_observation_fraction=float(np.mean(new>0)),both_new_and_lost_fraction=float(np.mean((new>0)&(lost>0))),mean_neighbor_jaccard=float(np.nanmean(jaccard))))
            keys=list(frames[0][-1]);window_structure.append(dict(**m,n_frames=101,**{key:float(np.mean([f[-1][key] for f in frames])) for key in keys}))
            # Incremental files make the first cells inspectable while later ones run.
            for fn,rows in [('angular_shells.csv',angular),('angular_histograms.csv',histograms),('solvation.csv',solvation),('spatial_reference.csv',spatial),('contact_histories.csv',histories),('neighbor_identity.csv',neighbors),('frame_structure.csv',frame_structure),('window_structure.csv',window_structure)]:dumpcsv(args.out/fn,rows)
            print('WINDOW',meta['cell'],block*100,'angular5p5',angular[-4]['excess_antiparallel_fraction'],'elapsed',round(time.time()-T,1),flush=True)
        ncell+=1
        if args.limit_cells and ncell>=args.limit_cells:break
       if args.limit_cells and ncell>=args.limit_cells:break
      if args.limit_cells and ncell>=args.limit_cells:break
    # The final cell's block100 snapshot follows its last window; flush once
    # again after the loop rather than relying on the next cell's window flush.
    for fn,rows in [('angular_shells.csv',angular),('angular_histograms.csv',histograms),('solvation.csv',solvation),('spatial_reference.csv',spatial),('contact_histories.csv',histories),('neighbor_identity.csv',neighbors),('frame_structure.csv',frame_structure),('window_structure.csv',window_structure)]:dumpcsv(args.out/fn,rows)
    definition=dict(duration='24 x 10 ns',window_times_ps=[[2900,3000],[7900,8000]],
        cadence_ps=1,frames_per_window=101,contact_origins_ps='0,10,...,100-lag within each window',
        AN_axis='nitrile carbon type6 to nitrogen type5, unit vector, native whole molecule',
        angular_reference='exact permutations without replacement within floor(solvent-relative z/4Angstrom) strata; positions unchanged; singleton axes fixed',
        spatial_reference='actual per-molecule z retained; independent uniform x,y on 32x32 periodic square; exact sphere area pi*max(0,r^2-dz^2)/area for r<16Angstrom; no excluded-volume correlations',
        solvent_reference='exact solvent species-label permutation within4Angstrom solventcenter z strata; molecularCOM positions retained; molecularsize correlations not preserved',
        shell_edges_A=SHELLS,cos_bin_edges=CBINS.tolist(),cell_n=ncell,
        initial_faces='sign of each AN molecularCOM z relative to solvent circular mass center at native production t0, verified64perface',
        uncertainty='native observations within a cell are dependent; calculate between-cell means and sampleSD separately within family/composition/window')
    (args.out/'DEFINITIONS.json').write_text(json.dumps(definition,indent=2));(args.out/'SOURCE_MANIFEST.json').write_text(json.dumps(sources,indent=2))
    print('COMPLETE cells',ncell,'angular',len(angular),'sources',len(sources),flush=True)

if __name__=='__main__':T=time.time();main()
