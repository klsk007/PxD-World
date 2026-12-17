"""Print-ready 3-column comparison. Figures never infer an incomplete EPC sum."""
import numpy as np
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter1d
from epc import plot_curve
from generate import ROOT,CASES
from audit import load
BLUE='#136896'
AMBER='#B65311'
INK='#132F42'
GREY='#486072'
RULE='#CDDBE2'
RED='#A2283C'
STATUS={'Pending':GREY,'Pass':'#087150','Caveat':'#995812','Fail':RED}
def fmt(x,n=2): return '—' if x is None else f'{x:.{n}f}'
def pretty(f): return f.replace('H6','H₆')
def figure(data,ref):
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9.6,'text.color':INK,'axes.labelcolor':INK,
        'xtick.color':GREY,'ytick.color':GREY,'axes.spines.right':False,'axes.spines.top':False,
        'axes.edgecolor':'#9AB1BF','axes.linewidth':.8,'axes.axisbelow':True,'grid.color':'#DDE7EC','grid.linewidth':.55,
        'xtick.major.size':3,'ytick.major.size':3,'lines.solid_capstyle':'round','figure.facecolor':'white'})
    fig=plt.figure(figsize=(15,13))
    fig.text(.055,.959,'Cubic ruthenium hydrides at ambient pressure',fontsize=21,weight='bold')
    fig.text(.055,.933,'QE 7.6   /   PBE, 96 Ry   /   4³ DFPT → 12³ interpolation   /   Allen–Dynes with μ* = 0.10',color=GREY,fontsize=11)
    legend=[Line2D([],[],color=AMBER,lw=2,label='PxD-World v2.2 / OMat24'),Line2D([],[],color=BLUE,lw=2,label='QE DFT / DFPT')]
    fig.legend(handles=legend,loc='upper right',bbox_to_anchor=(.976,.982),frameon=False,fontsize=10.6)
    if not data['complete']:
        fig.text(.966,.914,'IN PROGRESS    '+data['assembled_utc'][:16].replace('T',' ')+' UTC',ha='right',color=RED,weight='bold')
    grid=fig.add_gridspec(3,3,left=.055,right=.967,top=.845,bottom=.277,hspace=.38,wspace=.20,height_ratios=[1,1.35,1])
    spectra=[]
    for f in CASES:
        p=ref['materials'][f]
        y=np.array(plot_curve(np.array(p['frequencies_meV']),np.array(p['results']['20']['alpha2F_weights_meV']))[0])
        spectra.append(y)
    rows=list(data['materials'].values())
    ytop=max([max(y) for y in spectra]+[max(m['epc']['results']['20']['plot_alpha2F']) for m in rows if m['epc']])
    tcmax=max([55]+[r['tc_allen_dynes_K'] or 0 for m in rows if m['epc'] for r in m['epc']['results'].values()])
    ymin=min([-5]+[min(m['stability']['min_path_meV'],m['stability']['min_12_meV']) for m in rows if m['stability']]+[min(q['cm1'])*.1239842 for m in rows for q in m['completed_q']])
    for col,f in enumerate(CASES):
        m=data['materials'][f]
        refm=ref['materials'][f]
        q=m['epc']
        s=m['stability']
        fail=m['verdict']=='Fail'
        a=fig.add_subplot(grid[0,col])
        x0,_,w,_=a.get_position().bounds
        fig.text(x0,.874,pretty(f),fontsize=15,weight='bold')
        fig.text(x0+w,.875,m['verdict'].upper(),ha='right',color=STATUS[m['verdict']],fontsize=11,weight='bold')
        a.plot(np.arange(2501)/10,spectra[col],color=AMBER,lw=1.55)
        if q:
            a.plot(q['plot_meV'],q['results']['20']['plot_alpha2F'],lw=1.45,color=BLUE)
            if fail: a.text(.98,.91,'Positive modes only',ha='right',transform=a.transAxes,color=RED,fontsize=9)
        else: a.text(.97,.89,f"DFPT   {len(m['completed_q'])} / 8 q points",ha='right',transform=a.transAxes,color=BLUE)
        a.set(xlim=(0,240),xticks=[0,50,100,150,200],xlabel='Phonon energy (meV)',ylim=(None,ytop*1.15))
        if col==0: a.set_ylabel('α²F  at 20 mRy')
        a.grid(axis='y')
        g=grid[1,col].subgridspec(1,2,width_ratios=[4.1,1],wspace=.035)
        b=fig.add_subplot(g[0,0])
        dos=fig.add_subplot(g[0,1],sharey=b)
        b.set_ylim(ymin-6,240)
        b.axhspan(ymin-6,0,color='#FCE7E8'); b.axhline(0,lw=.7,c=RED)
        if s:
            path=s['path']
            for i,j in path['segments']: b.plot(path['x'][i:j],np.array(path['frequencies_meV'])[i:j],lw=.78,c=BLUE)
            b.set_xticks(path['ticks'],path['labels'],fontsize=8.4)
            b.set_xlim(0,path['x'][-1]); b.grid(axis='x')
            e=np.array(s['dos']['energy_meV'])
            density=np.array(s['dos']['states_per_meV'],float)
            dos.plot(gaussian_filter1d(np.nan_to_num(density),1.25/np.mean(np.diff(e))),e,lw=1.15,color=BLUE)
            b.set_xlabel('FCC path')
        else:
            for r in m['completed_q']:
                en=np.array(r['cm1'])*.1239841984
                b.scatter([r['index']]*len(en),en,c=np.where(en<0,RED,BLUE),marker='_',s=86,lw=1.2)
            b.set(xlim=(.45,8.55),xticks=range(1,9),xlabel='Irreducible q index  (raw DFPT)')
        b.grid(axis='y')
        if col==0: b.set_ylabel('Signed phonon energy (meV)')
        pd=refm['dos_12']
        dos.plot(gaussian_filter1d(pd['states_per_meV'],12.5),pd['energy_meV'],lw=1.15,color=AMBER)
        dos.tick_params(left=False,labelleft=False,bottom=False,labelbottom=False); dos.set_xlim(left=0); dos.set_xlabel('DOS')
        c=fig.add_subplot(grid[2,col])
        c.axvspan(15,25,color='#EDF3F6')
        c.plot([15,20,25],[refm['results'][str(z)]['tc_allen_dynes_K'] for z in [15,20,25]],'o-',color=AMBER,lw=1.8,ms=5)
        if q and not fail:
            pts=sorted((int(k),v['tc_allen_dynes_K']) for k,v in q['results'].items())
            c.plot(*zip(*pts),'o-',color=BLUE,lw=1.6,ms=4)
        if fail: c.text(.5,.20,'No harmonic T$_c$ for the unstable phase',color=RED,ha='center',transform=c.transAxes,fontsize=9.5)
        elif not q: c.text(.5,.17,'DFPT integration pending',color=BLUE,ha='center',transform=c.transAxes)
        c.set(xlim=(3,52),ylim=(0,tcmax*1.12),xticks=[5,10,15,20,25,30,40,50],xlabel='Electronic broadening (mRy)')
        if col==0: c.set_ylabel('$T_c$  (K)')
        c.grid(axis='y')
    table=fig.add_axes([.055,.086,.912,.132]); table.axis('off')
    fig.text(.055,.228,'20 mRy comparison',weight='bold',fontsize=12.5)
    fig.text(.967,.228,'Paired entries show PxD / QE. Spin and volume shifts are per primitive cell.',ha='right',color=GREY,fontsize=9.8)
    headers=['Cell','a  (Å)','ΔV  (%)','|M|  (μB)','ΔE  (meV)','Min.  (meV)','N(E$_F$)','λ','ω$_{log}$  (K)','T$_c$  (K)']
    arr=[]
    for f,m in data['materials'].items():
        r=m['reference']; p=m['relaxed'] or {}; st=m['stability'] or {}; mag=m['spin'].get('20',{})
        line=[pretty(f),fmt(r['a_A'],3)+' / '+fmt(p.get('a_A'),3),fmt(p.get('delta_volume_percent'),3),
              fmt(mag.get('absolute_muB'),5),fmt(mag.get('delta_E_meV'),4),fmt(r['min_12_meV'])+' / '+fmt(st.get('min_12_meV'))]
        for k,n in [('N_EF_both_eV',2),('lambda_epc',2),('omega_log_K',0),('tc_allen_dynes_K',1)]:
            val=m['comparison']['20'][k]
            qe=val['QE']
            if k=='N_EF_both_eV' and m['completed_q']: qe=m['completed_q'][0]['N_EF_both_eV']['20']
            if m['verdict']=='Fail' and k!='N_EF_both_eV': qe=None
            line.append(fmt(val['PxD'],n)+' / '+fmt(qe,n))
        arr.append(line)
    mat=table.table(cellText=arr,colLabels=headers,bbox=(0,0,1,1),colWidths=[.103,.128,.074,.083,.086,.122,.108,.092,.10,.104],cellLoc='center')
    mat.auto_set_font_size(False); mat.set_fontsize(9.7)
    for (r,c),cell in mat.get_celld().items():
        cell.set_linewidth(0); cell.set_facecolor(INK if not r else ('#EDF3F6' if r%2 else '#F8FAFB'))
        if not r: cell.set_text_props(color='white',weight='bold')
        if c==0 and r: cell.set_text_props(weight='bold')
    fig.text(.055,.059,'Minima exclude the three Γ translations on 12³. Negative energies denote imaginary frequencies. N(E$_F$) includes both spins in states/eV per formula unit.',fontsize=9.7,color=GREY)
    fig.text(.055,.039,'Spectra use a 2 meV Gaussian for display. DOS curves use 1.25 meV smoothing. Dashes denote unavailable or physically undefined estimates.',fontsize=9.7,color=GREY)
    fig.savefig(ROOT/'dfpt_validation_summary.png',dpi=240,facecolor='white')
    plt.close(fig)
if __name__=='__main__': figure(load(ROOT/'summary.json'),load(ROOT/'reference.json'))
