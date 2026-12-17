"""Fetch audit artifacts by SSH without transferring large wavefunctions or charge files."""
from pathlib import Path
import io,tarfile,subprocess,hashlib,sys
ROOT=Path(__file__).resolve().parent
SSH=['ssh','-o','BatchMode=yes','-i','C:/Users/DELL/.ssh/hpclogin_sdiat_ed25519','xin.chen@hpclogin.sdiat.cn']
REMOTE='/public/home/xin.chen/running/PxD_EPC/gnome_dfpt_validation'
def shell(s):
    return subprocess.check_output([*SSH,'cd '+REMOTE+' && '+s])
def pull():
    # Keep only saved QE outputs. Incomplete logs are snapshots; .done gates final analysis.
    files=shell(r"""shopt -s nullglob
for x in binaries.sha256 runs/*/{*.in,*.out,*.err,*.log,*.json,*.done,*.npz,*.freq,*.modes,*.dos,*.fc,*.fc.*,lambda,events,dyn[0-9]*,elph_dir/*,elph.gamma.*,a2F.dos*,out/audit.a2Fsave,out*/audit.save/data-file-schema.xml,submitted/*,controls/*,dense/*,handoff_ready,restart*/*,*.sha256}; do
    if [[ -f "$x" ]]; then echo "$x"; fi
done | xargs -r stat -c "%n %s"
for x in runs/*/{soft,released,narrow,fine,gamma*,gamma*/transfer}/{*.in,*.out,*.err,*.log,*.json,*.done,events,receipt,date,dyn1,out*/audit.save/data-file-schema.xml}; do
    if [[ -f "$x" ]]; then echo "$x"; fi
done | xargs -r stat -c "%n %s" """).decode().splitlines()
    import re,shlex
    todo=[]
    for line in files:
        path,size=line.rsplit(' ',1)
        if not re.fullmatch('[a-zA-Z0-9_./+-]+',path) or '..' in path or path.startswith('/'):
            raise ValueError(path)
        dest=ROOT/path
        if not dest.is_file() or dest.stat().st_size!=int(size) or path.endswith(('.xml','.json','.done','events')):
            todo.append(path)
    if not todo: return
    # tar can warn on in-progress output changes; next pull rechecks lengths and completed hashes.
    cmd="tar --ignore-failed-read -czf - -- "+' '.join(map(shlex.quote,todo))
    result=subprocess.run([*SSH,'cd '+REMOTE+' && '+cmd],stdout=subprocess.PIPE)
    if result.returncode not in (0,1): result.check_returncode()
    with tarfile.open(fileobj=io.BytesIO(result.stdout),mode='r:gz') as ar:
        for obj in ar:
            if not obj.isfile() or obj.name not in todo: raise ValueError(obj.name)
            output=ROOT/obj.name
            output.parent.mkdir(exist_ok=True,parents=True)
            content=ar.extractfile(obj).read()
            if len(content)!=obj.size: raise ValueError(obj.name)
            output.write_bytes(content)
    print('Received',len(todo),'files,',len(result.stdout),'bytes compressed')
    for marker in sorted((ROOT/'runs').rglob('*.done')):
        for line in marker.read_text().splitlines():
            h,p=line.split()
            path=marker.parent/p
            if hashlib.sha256(path.read_bytes()).hexdigest()!=h:
                raise ValueError(f'File inconsistent with remote completion record: {path}')
if __name__=='__main__': pull()
