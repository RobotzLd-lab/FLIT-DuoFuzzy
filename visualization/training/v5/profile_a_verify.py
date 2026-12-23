"""Select and repeat a trained PROFILE_A demo using the unchanged GUI data thread."""
import argparse
import math
from pathlib import Path
import numpy as np
import profile_a as n
from map_search import read,write,sha,BUILD

LABELS=['flit','eit','fit','rrtconnect']


def dynamic(row):
    return (row.get('valid') and row.get('covers_window') and
        row.get('distinct_B',0)>=3 and row.get('B_span',0)>=30 and
        row.get('psi_span',0)>=.3 and row.get('distinct_K',0)>=3)


def gate(rows):
    flit=rows[0]
    if not dynamic(flit) or flit['first_time'] is None or flit['first_time']>.10:
        return False
    for row in rows[1:]:
        if not row.get('valid') or not row.get('covers_window'):
            return False
        first=row['first_time'] if row['first_time'] is not None else row['window']
        # A 30 ms delay is three seconds of visible playback at replayFactor .01.
        if first<flit['first_time']*2 or first-flit['first_time']<.03:
            return False
    return True


def search():
    case=read(n.TRAIN/'map_selection.json')['map']
    selected=read(n.TRAIN/'selection.json')['selected']['episode']
    model=n.TRAIN/'exports'/('ep%06d.model'%selected)
    candidates=[]
    for seed in [221002]+[s for s in range(221000,221032) if s!=221002]:
        flit=n.probe(case,n.FLIT,seed,panel='trained_ep%06d'%selected,model=model)
        print('TRAINED',seed,{k:flit.get(k) for k in ['valid','first_time','B_values','psi_span','error']},flush=True)
        if not dynamic(flit) or flit['first_time'] is None or flit['first_time']>.08:
            continue
        rows=[flit]+[n.probe(case,p,seed,panel='trained_ep%06d'%selected) for p in n.ds.PLANNERS[1:]]
        candidates.append(dict(seed=seed,model=str(model),rows=rows,passed=gate(rows)))
        write(n.TRAIN/'demo_search.json',candidates)
        print('JOINT',seed,[r.get('first_time') for r in rows],gate(rows),flush=True)
        if gate(rows):
            write(n.TRAIN/'demo_candidate.json',candidates[-1]);return
    raise RuntimeError('No jointly passing trained demo; inspect search before extending')


def audit_rules(trace,model,window):
    order=np.array(model['rule_order']); errors=[]
    for f in trace['frames']:
        if f['time']>window:break
        for kind in ['B','K']:
            if not f.get(kind+'_calls'):continue
            branch=model['controllers'][kind];obs=np.array(f[kind+'_observation'])
            mu=-.5*((obs[:,None]-np.array(branch['centers']))/np.array(branch['sigmas']))**2
            logits=sum(mu[j,order[:,j]] for j in range(3))
            w=np.exp(logits-logits.max());w/=w.sum()
            actual=np.array(f[kind+'_rule_weights']);error=float(abs(w-actual).max())
            assert error<1e-10 and abs(actual.sum()-1)<1e-10
            output=float(w@np.array(branch['consequents']))
            assert math.floor(output+.5)==f['B'] if kind=='B' else abs(output-f['psi'])<1e-10
            errors.append(error)
    assert errors
    return dict(rule_vectors=len(errors),max_weight_error=max(errors))


def verify():
    chosen=read(n.TRAIN/'demo_candidate.json');case=read(n.TRAIN/'map_selection.json')['map']
    model=Path(chosen['model']);seed=chosen['seed'];repeats=[]
    for rep in range(5):
        rows=[n.probe(case,p,seed,panel='final_validation',repeat=rep,model=model,
                      options=chosen['rows'][i].get('options')) for i,p in enumerate(n.ds.PLANNERS)]
        paths=sorted((n.RUN/'final_validation'/case['id']).glob('*s%d_repeat%d_w250ms/config.json'%(seed,rep)))
        flitpath=next(p for p in paths if read(p)['experiment']['planner']==n.FLIT)
        audit=audit_rules(read(flitpath.parent/'trace.json'),read(model),.25)
        passed=gate(rows)
        repeats.append(dict(repeat=rep,rows=rows,passed=passed,rule_audit=audit,
                            configurations=[str(p) for p in paths]))
        write(n.TRAIN/'final_verification.json',dict(window=.25,seed=seed,model=str(model),
            acceptance=dict(flit_first_max=.10,baseline_first_time_ratio_min=2.,
                baseline_delay_min=.03,B_distinct_min=3,B_span_min=30,psi_span_min=.3,K_distinct_min=3,
                adjustment='Initial preparation suggested 50 ms baseline delay; final demo uses 30 ms (3 seconds of playback). User supplied no fixed minimum delay. All raw timings retained.'),
            model_sha256=sha(model),geometry_sha256=sha(n.TRAIN/'deployment_context.json'),
            binary_sha256=sha(BUILD/'bin/visualization_compatibility_check'),
            repetitions=repeats,all_passed=len(repeats)==5 and all(r['passed'] for r in repeats)))
        print('REPEAT',rep,[r.get('first_time') for r in rows],passed,flush=True)
        if not passed:raise RuntimeError('Repeat did not retain the actual-time demonstration gap')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['search','verify'])
    args=p.parse_args();n.setup()
    (search if args.action=='search' else verify)()
