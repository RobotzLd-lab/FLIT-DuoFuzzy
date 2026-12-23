"""Repeat the selected V6 demonstration using the actual visualizer data thread.

Acceptance follows the user's latest request: EIT/FIT may remain on detours.
No constraint requires two improvements or convergence by the window end.
"""
import math
import numpy as np
from variant_search import *

DEST = BASE/'runs/pb2_variant_v6_r093_pilot1'
POLICY = ROOT/'models/rules/flit_fe14ef6e.model'
CASES = [(FLIT, {}), ('defaultEITstar', {'batchSize':75}),
         ('defaultFITstar', {'batchSize':75}),
         ('defaultRRTConnect', {'maxEdgeLength':{'2d':.6}})]


def audit_rules(trace):
    model=read(POLICY); order=np.array(model['rule_order']); errors=[]
    for f in trace['frames']:
        if f['time']>.2:
            break
        for kind in ['B','K']:
            if not f.get(kind+'_calls'):
                continue
            branch=model['controllers'][kind]
            obs=np.array(f[kind+'_observation'])
            mu=-.5*((obs[:,None]-np.array(branch['centers']))/np.array(branch['sigmas']))**2
            logits=sum(mu[j,order[:,j]] for j in range(3))
            w=np.exp(logits-logits.max());w/=w.sum()
            actual=np.array(f[kind+'_rule_weights'])
            err=float(abs(w-actual).max()); errors.append(err)
            assert err<1e-10 and abs(actual.sum()-1)<1e-10
            value=float(w@np.array(branch['consequents']))
            if kind=='B':
                assert math.floor(value+.5)==f['B']
            else:
                assert abs(value-f['psi'])<1e-10
    return dict(checked_rule_vectors=len(errors),max_weight_error=max(errors))


def main():
    case=read(RUN/'maps/r093/map.json'); repeats=[]
    for rep in range(5):
        rows=[probe(case,p,160070,o,panel='final_v6_validation',repeat=rep,
                    window=.2,model=POLICY) for p,o in CASES]
        flit=rows[0]
        assert flit['valid'] and flit['covers_window'] and flit['flit_visual_gate']
        for r in rows[1:]:
            assert r['valid'] and r['covers_window']
            r['first_ratio_to_flit_near']=r['first_cost']/flit['near_cost']
            r['end_ratio_to_flit_near']=r['events'][-1]['cost']/flit['near_cost']
            r['detour_separation']=separation(r['events'][-1]['path'],flit['near_path'])
            r['late_similar_route_time']=next((e['time'] for e in r['events']
                if e['cost']<=1.10*flit['near_cost']),None)
            r['latest_user_gate']=r['first_time']>=flit['near_time']+.01 and r['first_ratio_to_flit_near']>=1.20 and (
                r['end_ratio_to_flit_near']>=1.20 or
                (r['late_similar_route_time'] is not None and
                 r['late_similar_route_time']>=flit['near_time']+.06 and
                 r['late_similar_route_time']>=r['first_time']+.04))
            if r['planner']!='defaultRRTConnect':
                r['latest_user_gate'] &= r['detour_separation']>=.10
            else:
                r['latest_user_gate'] &= len(r['events'])==1
            assert r['latest_user_gate'], r
        paths=sorted((RUN/'final_v6_validation/r093').glob('*_repeat%d_w200ms/config.json'%rep))
        paths=[p for p in paths if any(read(p)['experiment']['planner']==planner and
            all(read(p)['planner'][planner]['options'].get(k)==v for k,v in options.items())
            for planner,options in CASES)]
        flit_path=next(p for p in paths if p.parent.name.startswith(FLIT))
        rule_audit=audit_rules(read(flit_path.parent/'trace.json'))
        repeats.append(dict(repeat=rep,rows=rows,rule_audit=rule_audit,
            configurations=[str(p) for p in paths]))
        write(DEST/'final_verification.json',dict(window=.2,seed=160070,
            criterion='Latest user request: FLIT near first, baselines may remain far',
            map_sha256=sha(DEST/'deployment_context.json'),model_sha256=sha(POLICY),
            binary_sha256=sha(BUILD/'bin/visualization_compatibility_check'),
            repetitions=repeats,all_passed=len(repeats)==5))
        print('PASS',rep,[(r['planner'],round(r['first_time'],5),round(r['events'][-1]['cost'],5)) for r in rows],flush=True)
    assert max(rep['rows'][0]['first_time'] for rep in repeats)+.01<min(
        r['first_time'] for rep in repeats for r in rep['rows'][1:])


if __name__=='__main__':
    main()
