"""Release the Mg cubic saddle along a frozen Γ eigenvector and re-minimize the 9-atom cell."""
from pathlib import Path
from generate import ROOT,put
d=ROOT/'runs'/'MgZrH6Ru'
p=d/'released'
p.mkdir(exist_ok=True)
head=(d/'raw.in').read_text().split('CELL_PARAMETERS')[0].replace('out_raw','out_release')
tail=(d/'soft'/'d8p04.in').read_text().split('CELL_PARAMETERS')[1]
put(p/'release.in',head+'CELL_PARAMETERS'+tail)
