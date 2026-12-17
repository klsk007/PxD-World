"""Generate exactly one ordered substitution in each one- or two-f.u. cell."""
from pathlib import Path
import json, hashlib
from ase.io import read, write
import spglib

spec=[
    ("MgZrH6Ru", "Li", "Li", "Mg", 1),
    ("CaZrH6Ru", "Na", "Na", "Ca", 1),
    ("LiNbH6Ru", "Li", "Zr", "Nb", 1),
    ("NaNbH6Ru", "Na", "Zr", "Nb", 1),
    ("LiMgZr2H12Ru2", "Li", "Li", "Mg", 2),
    ("Li2ZrNbH12Ru2", "Li", "Zr", "Nb", 2),
    ("NaCaZr2H12Ru2", "Na", "Na", "Ca", 2),
    ("Na2ZrNbH12Ru2", "Na", "Zr", "Nb", 2)]
parents={"Li":"0f97a7734c","Na":"1681f14701"}
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    data={}
    Path("cifs").mkdir(exist_ok=True)
    for name,base,old,new,n in spec:
        key=parents[base]
        source=Path("../gnome_supercond_screen/gpu")/key/"relaxed.traj"
        a=read(source).repeat((n,1,1))
        site=a.get_chemical_symbols().index(old)
        a[site].symbol=new
        a.info.clear()
        a.wrap()
        dest=Path("cifs")/(name+".cif")
        write(dest,a)
        b=read(dest)
        assert (b.symbols==a.symbols).all() and len(b)==9*n
        symmetry=spglib.get_spacegroup((b.cell,b.get_scaled_positions(),b.numbers),symprec=.01)
        data[name]=dict(parent=base+"ZrH6Ru",parent_id=key,parent_traj_sha256=digest(source),
                        nominal_e_per_fu=1/n,formula_units=n,repeats=[n,1,1],
                        site_index_0based=site,original=old,substitute=new,initial_spacegroup_0p01A=symmetry,
                        input_sha256=digest(dest))
        print(name,symmetry)
    Path("manifest.json").write_text(json.dumps(data,indent=2)+"\n")
if __name__=="__main__":
    main()

