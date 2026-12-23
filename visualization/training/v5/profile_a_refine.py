"""Screen alternate settings with frozen trained PROFILE_A weights and unchanged baselines."""
import copy
import math
import shutil
import argparse
from pathlib import Path
import variant_search as ds
from map_search import BASE, read, write, sha
from profile_a_verify import dynamic, audit_rules

OLD = BASE/'runs/pa2_v3_n05_train'
RUN = BASE/'runs/pa2_v4_screen'
NAME = 'profileA2D'
MODEL = BASE.parents[1]/'models/rules/flit_e9614f38.model'


def setup():
    ds.RUN, ds.NAME, ds.MODEL = RUN, NAME, MODEL
    if not (RUN/'protocol.json').exists():
        write(RUN/'before/ompl/pdt/parameters/demo/visualization_demo.json',read(OLD/'demo/flit.json'))
        planners = {}
        for label in ['flit','eit','fit','rrtconnect']:
            planners.update(read(OLD/'demo'/(label+'.json'))['planner'])
        write(RUN/'planner_configs.json',planners)
        write(RUN/'protocol.json',dict(source_model=str(MODEL),model_sha256=sha(MODEL),
            policy_frozen=True,trained_on_variant=False,baseline_options_unchanged=True,
            target='FLIT and FIT solve; FLIT earlier; EIT/RRTC unsolved within common window',
            initial_window=.25,widths=[.024,.020,.016,.012,.008,.004],
            same_seed_for_all=True,selected_demonstration_not_general_benchmark=True))


def case(width):
    import os, json
    from pathlib import Path
    cases = json.loads(Path(os.environ['FLIT_CASES_FILE']).read_text(encoding='utf-8'))
    return next(c for c in cases if c['width'] == width)


def gate(rows,window):
    l,e,f,r=rows
    return (all(x.get('valid') and x.get('covers_window') for x in rows)
        and dynamic(l) and l.get('first_time') is not None and f.get('first_time') is not None
        and l['first_time']<=.10 and f['first_time']-l['first_time']>=.03
        and f['first_time']>=2*l['first_time'] and f['first_time']<=window*.85
        and e.get('first_time') is not None and e['first_time']-f['first_time']>=.01
        and (r['first_time'] is None or r['first_time']-e['first_time']>=.01))


def screen(widths,start,end,window,seeds=None):
    for width in widths:
        c=case(width)
        for seed in (seeds if seeds is not None else range(start,end)):
            f=ds.probe(c,ds.PLANNERS[2],seed,panel='screen',window=window)
            print('FIT',width,seed,f.get('first_time'),f.get('valid'),flush=True)
            if not f.get('valid') or f.get('first_time') is None or f['first_time']>window*.85:
                continue
            l=ds.probe(c,ds.FLIT,seed,panel='screen',window=window)
            print('FLIT',width,seed,l.get('first_time'),l.get('B_values'),flush=True)
            if not dynamic(l) or l.get('first_time') is None or l['first_time']>.10 or f['first_time']-l['first_time']<.03 or f['first_time']<2*l['first_time']:
                continue
            r=ds.probe(c,ds.PLANNERS[3],seed,panel='screen',window=window)
            print('RRTC',width,seed,r.get('first_time'),flush=True)
            if not r.get('valid') or (r.get('first_time') is not None and r['first_time']-f['first_time']<.02):
                continue
            e=ds.probe(c,ds.PLANNERS[1],seed,panel='screen',window=window)
            rows=[l,e,f,r];ok=gate(rows,window)
            print('JOINT',width,seed,[x.get('first_time') for x in rows],ok,flush=True)
            if ok:
                chosen=dict(map=c,seed=seed,window=window,rows=rows,passed=True)
                chosen['acceptance']='Strict first-solution ranking FLIT < FIT < EIT < RRTC; unsolved RRTC allowed. No artificial delays.'
                write(RUN/'candidate.json',chosen)
                return


def verify():
    chosen=read(RUN/'candidate.json');c=chosen['map'];window=chosen['window'];seed=chosen['seed']
    repeats=[]
    for rep in range(5):
        rows=[ds.probe(c,p,seed,panel='validation',repeat=rep,window=window) for p in ds.PLANNERS]
        trace=next((RUN/'validation'/c['id']).glob(ds.FLIT+'_s%d_repeat%d_*/trace.json'%(seed,rep)))
        audit=audit_rules(read(trace),read(MODEL),window)
        repeats.append(dict(repeat=rep,rows=rows,passed=gate(rows,window),rule_audit=audit))
        write(RUN/'verification.json',dict(candidate=chosen,repetitions=repeats,
            all_passed=len(repeats)==5 and all(r['passed'] for r in repeats)))
        print('REPEAT',rep,[x.get('first_time') for x in rows],repeats[-1]['passed'],flush=True)
        if not repeats[-1]['passed']:
            raise RuntimeError('Candidate failed repeated validation')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['screen','verify'])
    p.add_argument('--widths',type=float,nargs='+',default=[.024,.020,.016,.012,.008,.004])
    p.add_argument('--start',type=int,default=221000);p.add_argument('--end',type=int,default=221032)
    p.add_argument('--window',type=float,default=.25)
    p.add_argument('--seeds',type=int,nargs='+')
    a=p.parse_args();setup()
    if a.action=='screen':screen(a.widths,a.start,a.end,a.window,a.seeds)
    else:verify()
