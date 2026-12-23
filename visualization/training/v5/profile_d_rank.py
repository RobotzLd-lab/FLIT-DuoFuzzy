"""PROFILE_D first-solution time AND first-incumbent cost selection. Real GUI traces only."""
import argparse,copy,math,shutil
from pathlib import Path
import variant_search as ds
import profile_c_rank as profile_c
from map_search import BASE,ROOT,BUILD,read,write,sha,rectangle,reference,rectangle_union_area
from profile_a_verify import dynamic,audit_rules
RUN=BASE/'runs/pd2_firstcost_v3_screen'
OLD=BASE/'runs/pd2_rules_v2'
PREV=BASE/'runs/pc2_alt_v4_screen'
NAME='profileD2D'
MODEL=OLD/'exports/ep000256.model'

def obstacles(s):
    return s.get('fixedObstacles', [])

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

def probe(c,p,seed,window=.3,panel='screen',repeat=None):
    return ds.probe(c,p,seed,window=window,panel=panel,repeat=repeat)

def display_dynamic(row):
    values=row.get('B_values',[])
    return (row.get('valid') and row.get('covers_window') and len(set(values))>=3
        and row.get('B_span',0)>=30 and row['B_span']/max(min(values),1)>=.10
        and row.get('psi_span',0)>=.3 and row.get('distinct_K',0)>=3)

def gate(rows,window):
    l,e,f,r=rows
    return (all(x.get('valid') and x.get('covers_window') and x.get('first_time') is not None for x in rows)
        and display_dynamic(l) and l['first_time']<f['first_time']<e['first_time']<r['first_time']
        and all(l['first_cost']<x['first_cost']-1e-9 for x in [f,e,r]))

def screen(ids,seeds,window):
    for ident in ids:
      c=read(RUN/'maps'/ident/'map.json')
      for seed in seeds:
        l=probe(c,ds.FLIT,seed,window)
        print('FLIT',ident,seed,l.get('first_time'),l.get('first_cost'),l.get('B_values'),l.get('error','')[-100:],flush=True)
        if not dynamic(l) or l.get('first_time') is None or l['first_time']>.14:continue
        f=probe(c,ds.PLANNERS[2],seed,window)
        print('FIT',ident,seed,f.get('first_time'),f.get('first_cost'),f.get('valid'),flush=True)
        if not f.get('valid') or f.get('first_time') is None or f['first_time']-l['first_time']<.02 or l['first_cost']>f['first_cost']*.95:continue
        e=probe(c,ds.PLANNERS[1],seed,window)
        print('EIT',ident,seed,e.get('first_time'),e.get('first_cost'),e.get('valid'),flush=True)
        if not e.get('valid') or e.get('first_time') is None or e['first_time']-f['first_time']<.02 or e['first_time']<f['first_time']*1.2 or l['first_cost']>e['first_cost']*.95:continue
        r=probe(c,ds.PLANNERS[3],seed,window);rows=[l,e,f,r];ok=gate(rows,window)
        print('JOINT',ident,seed,[(x.get('first_time'),x.get('first_cost')) for x in rows],ok,flush=True)
        if ok:
            write(RUN/'candidate.json',dict(map=c,seed=seed,window=window,rows=rows,passed=True,model=str(MODEL)));return

def verify():
    chosen=read(RUN/'candidate.json');c=chosen['map'];seed=chosen['seed'];window=chosen['window'];reps=[]
    for rep in range(5):
        rows=[probe(c,p,seed,window,panel='validation',repeat=rep) for p in ds.PLANNERS]
        trace=next((RUN/'validation'/c['id']).glob(ds.FLIT+'_s%d_repeat%d_*/trace.json'%(seed,rep)))
        audit=audit_rules(read(trace),read(MODEL),window)
        cost_comparisons=[dict(planner=r['planner'],flit_first_cost=rows[0].get('first_cost'),baseline_first_cost=r.get('first_cost'),baseline_final_cost=r['events'][-1]['cost'] if r.get('events') else None) for r in rows[1:]]
        reps.append(dict(repeat=rep,rows=rows,passed=gate(rows,window),rule_audit=audit,cost_comparisons=cost_comparisons))
        write(RUN/'verification.json',dict(candidate=chosen,repetitions=reps,all_passed=len(reps)==5 and all(x['passed'] for x in reps)))
        print('REPEAT',rep,[(r.get('first_time'),r.get('first_cost')) for r in rows],reps[-1]['passed'],flush=True)
        if not reps[-1]['passed']:raise RuntimeError('First-solution time/cost joint requirement failed')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['setup','screen','verify']);p.add_argument('--maps',nargs='+',default=['g01','g07','g13']);p.add_argument('--seeds',type=int,nargs='+',default=list(range(241000,241008)));p.add_argument('--window',type=float,default=.3)
    a=p.parse_args();setup()
    if a.action=='screen':screen(a.maps,a.seeds,a.window)
    elif a.action=='verify':verify()
