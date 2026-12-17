"""Independent tests of the two assumptions entering the nonmagnetic cubic EPC comparison."""
import numpy as np
import csv
from ase import Atoms
from ase.io import read,write
from generate import ROOT,CASES,describe
from figure import plt,Line2D,INK,BLUE,AMBER,GREY,RED,pretty
def export(materials):
    d=ROOT/'dft_cifs'
    d.mkdir(exist_ok=True)
    for f,r in materials.items():
        variants={'cubic':r['relaxed'],'unprojected':r['stages'].get('raw',{}).get('geometry'),
                  'I-4':(r['extra_checks'].get('released',{}).get('analysis') or {}).get('geometry')}
        for label,g in variants.items():
            if not g: continue
            a=Atoms(g['symbols'],cell=g['cell_A'],scaled_positions=g['fractional'],pbc=True)
            p=d/(f+'_'+label+'.cif')
            write(p,a,format='cif')
            rec=describe(read(p))
            np.testing.assert_allclose(rec['ru_h_all_A'],g['ru_h_all_A'],atol=1e-9,rtol=0)
            assert rec['spacegroup_at_0p002A']==g['spacegroup_at_0p002A']
def plot(data):
    mats=data['materials']
    export(mats)
    with (ROOT/'imaginary_modes.csv').open('w',encoding='utf-8',newline='') as output:
        rows=csv.writer(output)
        rows.writerow(['cell','sampling','iq_1based','q1','q2','q3','mode_1based','signed_cm-1','signed_meV',
            'dominant_mass','H_mass','H_displacement','A_mass','Zr_mass','Ru_mass','on_4x4x4'])
        for f,rec in mats.items():
            if not rec.get('stability'): continue
            for where in ('direct','grid','path'):
                for mode in rec['stability'][where]['imaginary']:
                    weight=mode['mass_weight']
                    rows.writerow([f,where,mode['q_index_1based'],*mode['q_frac'],mode['mode_1based'],mode['cm1'],mode['meV'],
                        mode['dominant'],weight['H'],mode['displacement_weight']['H'],weight[f[:2]],weight['Zr'],weight['Ru'],mode['on_dfpt_grid']])
    m=mats['MgZrH6Ru']; soft=m['extra_checks']['soft']['analysis']
    if not soft or soft['missing']: return
    colors=[BLUE,AMBER,'#008472']
    fig=plt.figure(figsize=(12,8))
    fig.text(.07,.942,'Magnetic competition and the Mg hydrogen instability',weight='bold',fontsize=17)
    fig.text(.07,.906,'Fixed cubic geometries   /   0 GPa PBE   /   0.15 starting polarization on Zr and Ru',color=GREY,fontsize=10)
    grid=fig.add_gridspec(2,2,left=.08,right=.965,bottom=.12,top=.817,wspace=.27,hspace=.53)
    a,b,c,d=[fig.add_subplot(s) for s in grid]
    for f,col in zip(CASES,colors):
        ds=mats[f]['spin']
        for n,marker,style in [(16,'o','--'),(24,'s','-'),(32,'D','')]:
            if n==32: widths=[5]
            else: widths=[5,10,15,20]
            z=[(j,ds.get(f'k{n}s{j}')) for j in widths if ds.get(f'k{n}s{j}')]
            for ax,key in [(a,'absolute_muB'),(b,'delta_E_meV')]:
                ax.plot([x for x,_ in z],[v[key] for _,v in z],color=col,ls=style,lw=1.4 if n==24 else 1,
                        marker=marker,mec=col,mfc=col if n==24 else 'white' if n==16 else 'none',
                        ms=4.2 if n!=32 else 8,zorder=5 if n==32 else 3)
    for ax in (a,b):
        ax.set(xlim=(4,21),xticks=[5,10,15,20],xlabel='SCF Gaussian width (mRy)')
        ax.grid(axis='y')
    a.set_ylabel('Absolute moment (μB/f.u.)')
    b.set_ylabel('FM − NM  (meV/f.u.)')
    b.axhline(0,lw=.7,color=INK)
    a.set_title('a   Residual magnetization',loc='left',weight='bold',pad=10)
    b.set_title('b   Magnetic energy gain',loc='left',weight='bold',pad=10)
    handles=[Line2D([],[],color=x,label=pretty(f),lw=2) for f,x in zip(CASES,colors)]
    handles+=[Line2D([],[],marker=x,color=GREY,ls='',mfc='none' if x!='s' else GREY,label=y)
              for x,y in zip(('o','s','D'),('16³','24³','32³'))]
    fig.legend(handles=handles,ncol=6,frameon=False,loc='upper right',bbox_to_anchor=(.977,.901),columnspacing=1.3,handlelength=1.45,fontsize=9)
    c.set_title('c   Frozen Γ rotation in MgZrH₆Ru',loc='left',weight='bold',pad=10)
    x=np.linspace(-.04,.04,161)
    c.axhline(0,lw=.7,color=INK)
    c.plot(x,500*soft['omat_gamma']['K_eV_A2']*x*x,color=AMBER,lw=2,label='OMat24 harmonic')
    for prefix,col,marker,ms in [('d8',GREY,'o',7),('d12',BLUE,'x',5)]:
        pairs=soft['pairs']
        en=[pairs[prefix+'_04']['delta_E_minus_meV'],pairs[prefix+'_02']['delta_E_minus_meV'],0,
            pairs[prefix+'_02']['delta_E_plus_meV'],pairs[prefix+'_04']['delta_E_plus_meV']]
        c.plot([-.04,-.02,0,.02,.04],en,marker=marker,mfc='none',ms=ms,ls='-' if prefix=='d12' else '',color=col,label='PBE '+prefix[1:]+'³')
    c.grid(axis='y');c.set(xlabel='Signed H displacement (Å)',ylabel='Energy change (meV/f.u.)',xticks=[-.04,-.02,0,.02,.04])
    c.legend(loc='upper center',frameon=False,fontsize=8.8)
    d.set_title('d   In-plane H displacement pattern',loc='left',weight='bold',pad=10)
    geo=m['relaxed']
    atom=Atoms(geo['symbols'],cell=geo['cell_A'],scaled_positions=geo['fractional'],pbc=True)
    dx=atom.get_distances(8,range(9),mic=True,vector=True)
    direc=np.array(soft['mode']['direction_xyz'])
    d.axis('off'); d.set_aspect('equal'); d.set_xlim(-3.75,4.75); d.set_ylim(-2.32,2.32)
    for i in range(2,8):
        if np.linalg.norm(direc[i])<.01: continue
        x,y=dx[i,:2]
        x-=1.26
        d.plot([-1.26,x],[0,y],c='#B3C6D0',lw=2,zorder=0)
        d.scatter(x,y,s=220,fc='#DAEAF2',ec=BLUE,zorder=3)
        d.text(x,y,'H',ha='center',va='center',fontsize=8,zorder=4)
        u,v=direc[i,:2]
        d.annotate('',(x+.98*u,y+.98*v),(x+.19*u,y+.19*v),arrowprops={'arrowstyle':'-|>','mutation_scale':14,'color':RED,'lw':1.9})
    d.scatter(-1.26,0,s=510,c=INK); d.text(-1.26,0,'Ru',color='white',ha='center',va='center',weight='bold',fontsize=9)
    d.text(1.15,.93,'T₁ triplet at Γ',weight='bold',fontsize=10.5)
    d.text(1.15,.6,'View along [001]\nFour equatorial H move.\nThe two axial H are fixed.\nArrows omit the small\nalternating z component.',va='top',color=GREY,linespacing=1.45,fontsize=9.2)
    fig.text(.08,.04,'The electronic widths above change the self-consistent state. The bottom row uses the 20 mRy nonmagnetic state. Lines between calculations guide the eye.',fontsize=9,color=GREY)
    fig.savefig(ROOT/'magnetism_and_soft_mode.png',dpi=240)
    plt.close(fig)
if __name__=='__main__':
    from audit import load
    plot(load(ROOT/'summary.json'))
