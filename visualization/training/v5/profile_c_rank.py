"""Native ProfileC map selection using unchanged visualizer timing and baselines."""
import argparse
import copy
import math
from pathlib import Path
import variant_search as ds
from map_search import BASE,ROOT,BUILD,read,write,sha
from profile_a_verify import dynamic,audit_rules

RUN=BASE/'runs/pc2_rank_v3_screen'
OLD=BASE/'runs/pc2_rules_v2'
PROFILE_A=BASE/'runs/pa2_v3_n05_train'
NAME='profileC2D'
MODEL=OLD/'exports/ep000384.model'


def gate(rows,window):
    """User's ordering criterion; screening margins are preferences, not requirements."""
    l,e,f,r=rows
    return (all(x.get('valid') and x.get('covers_window') for x in rows)
        and dynamic(l) and all(x.get('first_time') is not None for x in [l,f,e])
        and l['first_time']<f['first_time']<e['first_time']
        and (r.get('first_time') is None or e['first_time']<r['first_time']))


def setup():
    ds.RUN,ds.NAME,ds.MODEL=RUN,NAME,MODEL
    from pathlib import Path
    import os
    import json
    target = RUN / 'maps.json'
    if target.exists():
        return
    cases = json.loads(Path(os.environ['FLIT_CASES_FILE']).read_text(encoding='utf-8'))
    if not isinstance(cases, list) or not cases:
        raise ValueError('Provide a non-empty list of experiment inputs')
    for item in cases:
        key = item['id']
        if not key.isalnum():
            raise ValueError('Expected an alphanumeric case ID')
        write(RUN/'maps'/key/'map.json', item)
    write(target, cases)


def probe(c,p,seed,panel='screen',window=.25,repeat=None):
    return ds.probe(c,p,seed,panel=panel,window=window,repeat=repeat)


def screen(ids,seeds,window):
    cases=read(RUN/'maps.json')
    for id in ids:
        c=next(c for c in cases if c['id']==id)
        for seed in seeds:
            f=probe(c,ds.PLANNERS[2],seed,window=window)
            print('FIT',id,seed,f.get('first_time'),f.get('valid'),flush=True)
            if not f.get('valid') or f.get('first_time') is None or f['first_time']>window*.85:continue
            l=probe(c,ds.FLIT,seed,window=window)
            print('FLIT',id,seed,l.get('first_time'),l.get('B_values'),l.get('error','')[-100:],flush=True)
            if not dynamic(l) or l.get('first_time') is None or l['first_time']>.10 or f['first_time']-l['first_time']<.03 or f['first_time']<2*l['first_time']:continue
            e=probe(c,ds.PLANNERS[1],seed,window=window)
            print('EIT',id,seed,e.get('first_time'),flush=True)
            if not e.get('valid') or e.get('first_time') is None or e['first_time']-f['first_time']<.01:continue
            r=probe(c,ds.PLANNERS[3],seed,window=window)
            rows=[l,e,f,r];ok=gate(rows,window)
            print('JOINT',id,seed,[x.get('first_time') for x in rows],ok,flush=True)
            if ok:
                write(RUN/'candidate.json',dict(map=c,seed=seed,window=window,rows=rows,passed=True,model=str(MODEL)))
                return


def verify():
    chosen=read(RUN/'candidate.json');c=chosen['map'];window=chosen['window'];seed=chosen['seed'];reps=[]
    for rep in range(5):
        rows=[probe(c,p,seed,panel='validation',window=window,repeat=rep) for p in ds.PLANNERS]
        trace=next((RUN/'validation'/c['id']).glob(ds.FLIT+'_s%d_repeat%d_*/trace.json'%(seed,rep)))
        audit=audit_rules(read(trace),read(MODEL),window)
        reps.append(dict(repeat=rep,rows=rows,passed=gate(rows,window),rule_audit=audit))
        write(RUN/'verification.json',dict(candidate=chosen,repetitions=reps,all_passed=len(reps)==5 and all(r['passed'] for r in reps)))
        print('REPEAT',rep,[x.get('first_time') for x in rows],reps[-1]['passed'],flush=True)
        if not reps[-1]['passed']:raise RuntimeError('Repeated ranking failed')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['screen','verify'])
    p.add_argument('--maps',nargs='+',default=['d00','d01','d02','d03'])
    p.add_argument('--seeds',type=int,nargs='+',default=list(range(231000,231008)))
    p.add_argument('--window',type=float,default=.25)
    a=p.parse_args();setup()
    if a.action=='screen':screen(a.maps,a.seeds,a.window)
    else:verify()
