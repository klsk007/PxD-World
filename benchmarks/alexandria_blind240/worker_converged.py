"""Two-stage claim queue. Writes complete results via same-directory atomic renames."""
import os, traceback, hashlib, json, gc, socket, sys
from epw_response import *

RUN=Path("results_beta_converged")
JOB=os.environ.get("JH_JOBID",os.environ.get("LSB_JOBID",str(os.getpid())))
HOST=socket.gethostname()
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def save(obj,dst):
    tmp=dst.with_suffix('.'+HOST+'.'+JOB+'.part')
    if dst.suffix=='.json':
        tmp.write_text(json.dumps(obj,allow_nan=False)+'\n')
    else:
        torch.save(obj,tmp)
    tmp.replace(dst)

def main():
    phase=sys.argv[1]
    assert phase in ('response','integrate','both')
    path='blind240_geometries.json'
    assert sha(path)=='603e125dd8900f4460c6a5989a0870c9d533d3f6936cd021af7b33cffa2a9dec'
    items=json.loads(Path(path).read_text())
    items.sort(key=lambda m:-len(m["symbols"]))
    for d in ('claims','failures','fd','predictions'):
        (RUN/d).mkdir(parents=True,exist_ok=True)
    prov=dict(host=HOST,job=JOB,checkpoint=sha(CKPT),response=sha('epw_response.py'),geometry=sha(path),worker=sha(__file__))
    assert prov['checkpoint']=='f346f61b246215407fb273a6a0302aa9115bbe693e40d37c40b3dc4774a8069c'
    print('worker',phase,prov)
    model=load_model()
    if phase!='response':
        from epw_integrate import integrate
        prov['integration']=sha('epw_integrate.py')
    for m in items:
        mid=m["mat_id"]
        fd=RUN/'fd'/(mid+'.pt')
        out=RUN/'predictions'/(mid+'.json')
        if out.exists() or (phase=='response' and fd.exists()) or (phase=='integrate' and not fd.exists()): continue
        lock=RUN/'claims'/mid
        try: lock.mkdir()
        except FileExistsError: continue
        t=time.time()
        try:
            (lock/'owner').write_text(HOST+' '+JOB)
            if out.exists() or (phase=='response' and fd.exists()): continue
            torch.cuda.reset_peak_memory_stats()
            a,vac=geometry(m)
            sc=mesh_sc(a,vac)
            print('start',mid,sc,len(a),time.strftime('%H:%M:%S'))
            if not fd.exists():
                ar,rel=relax(model,a)
                print('relaxed',mid,rel['reason'],rel['steps'],round(time.time()-t,2))
                cache=response(model,ar,sc)
                cache={k:v.cpu() if torch.is_tensor(v) else v for k,v in cache.items()}
                meta=dict(relaxation=rel,fd_provenance=prov,fd_wall_sec=round(time.time()-t,2),
                          fd_peak_GB=torch.cuda.max_memory_allocated()/1e9,vacuum_axis=vac)
                save((cache,meta),fd)
                del cache
                print('fd',mid,meta['fd_wall_sec'],meta['fd_peak_GB'])
            if phase!='response':
                t2=time.time()
                cache,meta=torch.load(fd,map_location='cuda:0',weights_only=False)
                for key in ['geometry','checkpoint','response']:
                    assert prov[key]==meta['fd_provenance'][key]
                assert sc==cache['sc']
                a.positions[:]=meta['relaxation']['positions']
                pred=integrate(model,a,vac,cache)
                del cache
                save(dict(mat_id=mid,status='ok',pred_sc=pred,provenance=prov,**meta,
                          integration_sec=time.time()-t2,wall_sec=meta['fd_wall_sec']+time.time()-t2),out)
                print('complete',mid,round(time.time()-t2,2))
        except Exception:
            trace=traceback.format_exc()
            (RUN/'failures'/f'{mid}.{HOST}.{JOB}.txt').write_text(trace)
            print('error',mid,trace)
            if 'cache' in locals(): del cache
        finally:
            (lock/'owner').unlink(missing_ok=True)
            lock.rmdir()
            gc.collect()
            torch.cuda.empty_cache()
    print('drained',HOST)
if __name__=='__main__': main()
