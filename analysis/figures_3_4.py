"""Reproduce Figures 3 and 4 from the deposited cell and bin tables."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'source_data'
OUT = Path('results')
OUT.mkdir(exist_ok=True)
CODES = (0,77,154,256)
ETHANE = ('0','15','30','50')
COLOR = ('#58A5D8','#55B8A5','#AD8ACD','#ED7B82')
MARKER = ('o','s','D','^')
TIMES = np.array([0,3,8,10])
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.8,'axes.labelsize':9.2,
                     'axes.edgecolor':'black','axes.labelcolor':'black','axes.linewidth':0.85,
                     'xtick.color':'black','ytick.color':'black','pdf.fonttype':42,
                     'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})

def layout():
    fig = plt.figure(figsize=(7,6.8))
    axes = np.array([[fig.add_axes((x,y,.358,.17)) for x in (.115,.613)]
                     for y in (.733,.425,.098)])
    for row, pair in enumerate(axes):
        for col, ax in enumerate(pair):
            ax.tick_params(length=3,pad=3)
            fig.text(.022 + .499*col,ax.get_position().y1+.005,'abcdef'[row*2+col],fontsize=12,weight='bold')
    for x,title in zip([.294,.792],['Shared starting AN packing (M)','Independently packed cells (I)']):
        fig.text(x,.933,title,ha='center',fontsize=9.5,weight='bold')
    handles=[Line2D([],[],color=c,marker=m,lw=1.4,ms=4,label=f'{p}% ethane') for c,m,p in zip(COLOR,MARKER,ETHANE)]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.526,1),ncol=4,frameon=False,columnspacing=1.5,handlelength=1.4)
    return fig, axes

def save(fig, name):
    fig.savefig(OUT/(name+'.pdf'))
    plt.close(fig)

def heatmap(ax,matrix,sd,colors,vmax):
    cmap=LinearSegmentedColormap.from_list('surface',colors)
    image=ax.imshow(matrix,interpolation='nearest',cmap=cmap,vmin=0,vmax=vmax,aspect='auto')
    for y in range(4):
        for x in range(4):
            ax.text(x,y,f'{matrix[y,x]:.1f}\n\xb1{sd[y,x]:.1f}',ha='center',va='center',fontsize=8.2,linespacing=1.0)
    ax.set(yticks=range(4),yticklabels=[p+'%' for p in ETHANE],xticks=range(4),xticklabels=TIMES,
           ylabel='Ethane in solvent',xlabel='Time in production (ns)')
    ax.spines[:].set_visible(False)
    ax.set_xticks(np.arange(.5,3,1),minor=True); ax.set_yticks(np.arange(.5,3,1),minor=True)
    ax.grid(which='minor',color='white',lw=1.5)
    ax.tick_params(which='both',length=0)
    return image

def colorbar(fig,image,maxvalue,caption):
    ax=fig.add_axes((.303,.337,.448,.011))
    cb=fig.colorbar(image,cax=ax,orientation='horizontal',ticks=np.linspace(0,maxvalue,5))
    cb.outline.set_linewidth(.55)
    cb.ax.tick_params(labelsize=7.8,length=2,pad=1.2)
    cb.set_label(caption,fontsize=8.6,labelpad=2)

def repeated(ax,x,y,mean,sd,c,m):
    for line in y:
        ax.plot(x,line,lw=.72,color=c,alpha=.38,zorder=1)
    ax.errorbar(x,mean,yerr=sd,fmt=m+'-',color=c,ms=4,lw=1.6,mec='black',mew=.4,elinewidth=.7,capsize=2,zorder=3)

def figure3():
    frame=pd.read_csv(DATA/'fig3_mixing.csv')
    f=frame[frame.time_ps.isin(TIMES*1000)].copy()
    assert len(f)==96 and not f.duplicated(['cell','time_ps']).any()
    s=pd.read_csv(DATA/'fig3_solvation.csv')
    s=s[(s.AN_depth=='all')&(s.window_end_ps==8000)&(s.nominal_code!=0)]
    assert len(s)==36
    fig,axs=layout()
    for col,family in enumerate('MI'):
        matrix=[]; std=[]
        for idx,(code,c,m) in enumerate(zip(CODES,COLOR,MARKER)):
            subset=f[(f.family==family)&(f.nominal_code==code)]
            sep=subset.pivot(index='replicate',columns='time_ps',values='absolute_face_mean_separation_A').to_numpy()
            assert sep.shape==(3,4)
            repeated(axs[0,col],TIMES,sep,sep.mean(axis=0),sep.std(axis=0,ddof=1),c,m)
            frac=100*subset.pivot(index='replicate',columns='time_ps',values='opposite_origin_fraction').to_numpy()
            matrix.append(frac.mean(axis=0)); std.append(frac.std(axis=0,ddof=1))
            if not code: continue
            local=s[(s.family==family)&(s.nominal_code==code)]
            local=100*local.pivot(index='replicate',columns='cutoff_A',values='conditional_ethane_excess').to_numpy()
            x=idx+np.array([-.18,.18])
            ax=axs[2,col]
            for rep,ys in enumerate(local):
                xr=x+(rep-1)*.04
                ax.plot(xr,ys,color=c,alpha=.63,lw=.85)
                ax.scatter(xr[0],ys[0],s=19,facecolor=c,edgecolor='black',lw=.4)
                ax.scatter(xr[1],ys[1],s=20,marker='D',facecolor='white',edgecolor=c,lw=.95)
            ax.plot(x,local.mean(axis=0),color=c,lw=1.6)
            for j,marker in enumerate(['o','D']):
                ax.errorbar(x[j],local[:,j].mean(),yerr=local[:,j].std(ddof=1),fmt=marker,ms=5.6,mfc=c if not j else 'white',mec='black',mew=.65,color=c,lw=.9,capsize=2.5)
        axs[0,col].set(xticks=TIMES,xlim=(-.3,10.3),ylim=(0,42),xlabel='Time in production (ns)',ylabel='Separation of original\nlayers (\u00c5)')
        ax=axs[1,col]
        im=heatmap(ax,np.array(matrix),np.array(std),['#FFF6D6','#F2CF77','#F2A17C','#E47E9A','#9B8FD4'],20)
        ax.set_title('AN contacts joining opposite faces',fontsize=8.9,pad=5)
        axs[2,col].axhline(0,color='black',lw=.65,ls=':')
        axs[2,col].set(xticks=[1,2,3],xticklabels=['15%','30%','50%'],xlim=(.5,3.5),ylim=(-3,9),
                       xlabel='Ethane in solvent',ylabel='Local ethane excess\n(percentage points)')
    colorbar(fig,im,20,'Share of AN-AN contacts joining opposite starting faces (%)')
    handles=[Line2D([],[],ls='',marker=m,mfc=fc,mec='black',color='black',label=l) for m,fc,l in [('o',COLOR[1],'6 \u00c5 neighborhood'),('D','white','8 \u00c5 neighborhood')]]
    fig.legend(handles=handles,ncol=2,loc='lower center',bbox_to_anchor=(.53,0),frameon=False)
    save(fig,'Figure_3_Layer_Mixing_and_Solvent_Neighborhoods')

def contrasts():
    records=[]
    bins=pd.read_csv(DATA/'fig4_distance_bins.csv')
    for cell,part in bins.groupby('cell',sort=False):
        r={'cell':cell}
        counts=part[['n_new','n_continuous']].to_numpy().T
        excess=part[['sum_new','sum_continuous']].to_numpy().T
        pooled=100*excess.sum(axis=1)/counts.sum(axis=1)
        joint=counts.min(axis=0)>0
        values=100*excess[:,joint]/counts[:,joint]
        matched=np.average(values[1]-values[0],weights=counts[:,joint].min(axis=0))
        records.append({'cell':r['cell'],'family':r['cell'][0],'code':int(r['cell'][1:4]),'replicate':int(r['cell'][-1]),
                        'shell_contrast_pp':pooled[1]-pooled[0],'matched_contrast_pp':matched,
                        'new_coverage_pct':100*counts[0,joint].sum()/counts[0].sum(),
                        'continuous_coverage_pct':100*counts[1,joint].sum()/counts[1].sum()})
    d=pd.DataFrame(records)
    assert len(d)==24 and not d.cell.duplicated().any()
    assert np.allclose(d[['shell_contrast_pp','matched_contrast_pp']].mean(),[25.48,1.01],atol=.005)
    d.to_csv(OUT/'distance_contrasts.csv',index=False)
    return d

def figure4():
    cells=pd.read_csv(DATA/'fig4_orientation.csv')
    assert len(cells)==192
    fig,axs=layout(); contrasts_df=contrasts()
    for col,family in enumerate('MI'):
        means=[]; sds=[]
        for idx,(code,c,m) in enumerate(zip(CODES,COLOR,MARKER)):
            subset=cells[(cells.family==family)&(cells.nominal_ethane_code==code)]
            for lo in (0,4):
                sub=subset[subset.shell_lower_A==lo]
                vals=100*sub.pivot(index='replicate',columns='time_ps',values='excess_antiparallel').to_numpy()
                assert vals.shape==(3,4)
                if lo==0:
                    x=TIMES+(idx-1.5)*.085
                    ax=axs[0,col]
                    ax.errorbar(x,vals.mean(axis=0),yerr=vals.std(axis=0,ddof=1),color=c,marker=m,lw=1.6,ms=4,mec='black',mew=.4,capsize=2,elinewidth=.7)
                    for rep,row in enumerate(vals): ax.scatter(x+(rep-1)*.043,row,s=10,color=c,edgecolor='black',lw=.25,zorder=2)
                else:
                    means.append(vals.mean(axis=0)); sds.append(vals.std(axis=0,ddof=1))
            sub=contrasts_df[(contrasts_df.family==family)&(contrasts_df.code==code)].sort_values('replicate')
            for rep,r in enumerate(sub.itertuples()):
                x=np.array([0,1])+(idx-1.5)*.05+(rep-1)*.011
                y=[r.shell_contrast_pp,r.matched_contrast_pp]
                axs[2,col].plot(x,y,lw=.95,alpha=.78,color=c,zorder=1)
                axs[2,col].scatter(x,y,s=22,marker=m,color=c,edgecolor='black',lw=.45,zorder=2)
        axs[0,col].set(xticks=TIMES,xlim=(-.35,10.35),ylim=(0,50),xlabel='Time in production (ns)',ylabel='Antiparallel excess\n(percentage points)')
        axs[0,col].text(.035,.06,'AN separation <4 \u00c5',transform=axs[0,col].transAxes,fontsize=8.5)
        im=heatmap(axs[1,col],np.array(means),np.array(sds),['#FFF6D6','#B8E5C9','#6CC4D0','#91A9DB','#AD8ACD'],14)
        axs[1,col].set_title('AN separation 4-5.5 \u00c5',fontsize=8.9,pad=5)
        axs[2,col].axhline(0,color='black',lw=.7,ls=':',zorder=0)
        axs[2,col].set(xticks=[0,1],xticklabels=['Full shell','Distance matched'],xlim=(-.23,1.23),ylim=(-9,35),
                       ylabel='Continuous \u2212 new\n(percentage points)')
    colorbar(fig,im,14,'Antiparallel excess (percentage points)')
    fig.text(.537,.02,'Each line in e and f follows one cell across the two comparisons.',ha='center',fontsize=8.7)
    save(fig,'Figure_4_Local_Orientational_Organization')

if __name__=='__main__':
    figure3()
    figure4()
