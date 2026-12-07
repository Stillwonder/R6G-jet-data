"""Replot third-generation numerical panels from public inputs.
Reproduces data content, not pixel-identical journal artwork; reference PDFs are separate.
"""
from pathlib import Path
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import ROOT,read_csv,save_json

def run(root,out):
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
    cond=read_csv(root/'data/per_condition.csv')
    energies=[6.5,13,20.5,31.5,56,84,114,168];cs=sorted({float(r['concentration_molL']) for r in cond})
    def save(fig,name):
        fig.savefig(out/(name+'.pdf'),bbox_inches='tight');fig.savefig(out/(name+'.png'),dpi=180,bbox_inches='tight');plt.close(fig)
    # Mean state and all six fractions: data of Fig. 7.
    fig,axs=plt.subplots(1,2,figsize=(9,5.5),sharey=True,layout='constrained')
    colors=['#ddefba','#7cc8c7','#2e9aa6','#c6b6e9','#a785d6','#7a5fb3']
    for r in cond:
        x=energies.index(float(r['energy_mJ']));y=cs.index(float(r['concentration_molL']))
        axs[0].scatter(x,y,c=[float(r['S'])],vmin=0,vmax=5,cmap='Blues',s=65,edgecolor='#33444c',linewidth=.4)
        start=x-.35
        for st,color in enumerate(colors):
            width=.7*int(r[f'S{st}_count'])/int(r['n_frames']);axs[1].barh(y,width,left=start,height=.34,color=color);start+=width
    for ax,title in zip(axs,['(a) Mean morphology state','(b) State composition']):
        ax.set(xticks=range(8),xticklabels=[str(e) for e in energies],yticks=range(7),yticklabels=[rf'$10^{{{np.log10(c):g}}}$' for c in cs],xlabel='Whole-beam pulse energy (mJ)',title=title)
        ax.tick_params(axis='x',labelrotation=45);ax.grid(alpha=.15);ax.set_axisbelow(True)
    axs[0].set_ylabel('R6G concentration (mol/L)')
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0,5),cmap='Blues'),ax=axs[0],fraction=.045,pad=.03,label='Mean state score',ticks=range(6))
    axs[1].legend([plt.Rectangle((0,0),1,1,color=c) for c in colors],[f'S{k}' for k in range(6)],ncol=3,loc='lower center',bbox_to_anchor=(.5,-.35),frameon=False)
    save(fig,'figure_07_morphology')
    # Fig. 8 eligibility: condition means only when Nact >= 10.
    a=np.full((7,8),np.nan)
    for r in cond:
        if int(r['n_active'])>=10:a[cs.index(float(r['concentration_molL'])),energies.index(float(r['energy_mJ']))]=float(r['Ba'])
    fig,ax=plt.subplots(figsize=(8,5),layout='constrained');im=ax.imshow(a,origin='lower',vmin=0,vmax=1,cmap='RdBu_r',aspect='auto')
    for y,x in zip(*np.where(np.isfinite(a))):ax.text(x,y,f'{a[y,x]:.2f}',ha='center',va='center',color='white' if abs(a[y,x]-.5)>.32 else '#111111',fontsize=9)
    ax.set(xticks=range(8),xticklabels=[str(e) for e in energies],yticks=range(7),yticklabels=[rf'$10^{{{np.log10(c):g}}}$' for c in cs],xlabel='Whole-beam pulse energy (mJ)',ylabel='R6G concentration (mol/L)',title='Transmitted-side segmented exterior area fraction')
    fig.colorbar(im,ax=ax,label=r'$B_a$; 0.5 = equal exterior areas')
    ax.text(0,-.19,'Blank: not sampled or fewer than 10 eligible frames',transform=ax.transAxes,fontsize=9)
    save(fig,'figure_08_area_fraction')
    fig,ax=plt.subplots(figsize=(6.5,3.8),layout='constrained')
    for c,color,style in [(1e-5,'#076667','-'),(1e-4,'#409aa5','-.'),(1e-3,'#7655a9',':')]:
        with np.load(root/'model/results'/f'v34_acoustic_c{c:.0e}_h2_rectangle.npz') as d:
            ax.plot(d['F_t_ns']/(96.5/1.16),d['Fplus'],color=color,ls=style,label=rf'$10^{{{int(np.log10(c))}}}$ mol/L')
    ax.axhline(.5,color='#333333',ls='--',lw=.8)
    for t in [50,90]:ax.axvline(t/(96.5/1.16),ls=':',color='#999999',lw=.6)
    ax.set(xlim=(.07,1.45),ylim=(0,1),xlabel=r'$t/(R/c_s)$',ylabel=r'$F_+(t)$',title='Single-phase early tensile redistribution')
    ax.legend(frameon=False,fontsize=9);save(fig,'figure_11_tensile')
    # Fig. S11 centerline data, with the same interior guard as the paper.
    with np.load(root/'model/inputs/acoustics/threeD_h2_dz4_dt0.25.npz') as d:
        x=d['coord_um'];inside=abs(x)<.85*96.5;mid=len(x)//2;fig,ax=plt.subplots(figsize=(6,3.6),layout='constrained')
        for key,label,color in [('p50_projected_straight_MPa','Straight rays','#409aa5'),('p50_refracted_matched_MPa','Refracted rays','#b84e67')]:ax.plot(x[inside]/96.5,d[key][mid,inside],label=label,color=color)
        ax.set(xlabel=r'$y/R$ at $x=z=0$',ylabel=r"$p'$ (MPa)",title='Equal deposited heat, 50 ns');ax.legend(frameon=False);save(fig,'figure_S11_equal_heat')
    save_json(out/'plot_manifest.json',dict(figures=['7','8','11','S11'],data_source='current V66 tables and stored simulation arrays',rendering='new portable data plots; reference PDFs retain exact manuscript artwork'))
    print('Replotted Figures 7, 8, 11 and S11')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--output-dir',type=Path)
    a=p.parse_args();run(a.root.resolve(),a.output_dir or a.root/'figures/reproduced')
