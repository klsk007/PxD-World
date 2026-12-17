"""One local monitoring loop for the existing calculation. No submissions or runtime limits."""
import contextlib,io,sys,time,traceback
from collect import pull,shell
from generate import ROOT
import report,soft
def status():
    return shell(r"""for d in runs/* runs/Mg*/{released,soft,gamma*/transfer}; do
    [[ -d "$d" ]] || continue
    ( cd "$d"; echo -n "$d "; tail -1 events 2>/dev/null |tr '\n' ' '; echo -n ' '; [[ -d controls ]] && tail -1 controls/events|tr '\n' ' '; echo "$(ls elph_dir/elph.inp* 2>/dev/null|wc -l)q"; )
done""").decode().strip()
def refresh():
    pull()
    if (ROOT/'runs/MgZrH6Ru/soft/o12zero.done').exists():
        with contextlib.redirect_stdout(io.StringIO()): soft.collect()
    with contextlib.redirect_stdout(io.StringIO()): data=report.build()
    for f,r in data['materials'].items():
        print(f,r['verdict'],len(r['completed_q']),'q',len(r['spin']),'spin pairs')
    return data
def watch():
    old=None
    while True:
        try:
            now=status()
            if old!=now or '--once' in sys.argv:
                print(now,flush=True)
                data=refresh()
                if data['complete'] or '--once' in sys.argv: break
                old=now
        except (Exception,):
            traceback.print_exc()
            if '--once' in sys.argv: raise
        time.sleep(300)
if __name__=='__main__': watch()
