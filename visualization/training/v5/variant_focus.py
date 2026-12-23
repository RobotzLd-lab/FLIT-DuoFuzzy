"""Adaptive screening using actual GUI frames only, including each path change."""
from variant_search import *


if __name__=='__main__':
    cases=read(RUN/'maps.json')
    cases=[c for c in cases if c['id']>='r064' or (c['scene']['free_volume']>=.52 and c['reference']['cost']<.86)]
    cases.sort(key=lambda c:(c['id']<'r064',c['reference']['cost']))
    options_list=[dict(batchSize=75),dict(batchSize=40,numInitialCollisionChecks=7),dict(batchSize=100)]
    results=[];pairs=[]
    for options in options_list:
        for seed in [160050,160051,160052]:
            for case in cases:
                r=probe(case,'defaultEITstar',seed,options,'adaptive_gui');results.append(r)
                print('EIT',case['id'],seed,options,r.get('first_ratio'),r.get('final_ratio'),r.get('detour_gate'),flush=True)
                if r.get('detour_gate') or (r.get('first_ratio') and r['first_ratio']>=1.25 and r['final_ratio']<=1.12 and r['path_separation']>=.1):
                    f=probe(case,'defaultFITstar',seed,options,'adaptive_gui');results.append(f)
                    pairs.append(dict(map=case['id'],eit=r,fit=f))
                    print('PAIR',case['id'],r.get('detour_gate'),f.get('detour_gate'),flush=True)
                write(RUN/'adaptive_gui_progress.json',dict(completed=len(results),pairs=pairs,
                    strong_pairs=[p for p in pairs if p['eit'].get('detour_gate') and p['fit'].get('detour_gate')]))
                if any(p['eit'].get('detour_gate') and p['fit'].get('detour_gate') for p in pairs):
                    print('JOINT_BASELINE_CANDIDATE_READY',flush=True)
                    raise SystemExit(0)
    print('NO_JOINT_BASELINE_GATE',flush=True)
