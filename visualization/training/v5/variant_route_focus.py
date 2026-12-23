"""Screen baselines only on new PROFILE_B maps that passed the FLIT feasibility gate."""
from variant_search import *


if __name__=='__main__':
    rows=[read(p) for p in (RUN/'route_flit_gui').glob('*/*/summary.json')]
    good=sorted([r for r in rows if r.get('flit_gate')],key=lambda r:r['first_time'])
    lookup={c['id']:c for c in read(RUN/'maps.json')}
    outcomes=[];pairs=[]
    for options in [dict(batchSize=100),dict(batchSize=40),dict(batchSize=75,numInitialCollisionChecks=7)]:
        for seed in range(160070,160078):
            for flit in good:
                c=lookup[flit['map']]
                e=probe(c,'defaultEITstar',seed,options,'route_baseline_gui');outcomes.append(e)
                print('EIT',c['id'],seed,options,e.get('first_ratio'),e.get('final_ratio'),e.get('detour_gate'),flush=True)
                if e.get('detour_gate') or (e.get('first_ratio') and e['first_ratio']>=1.20 and e['final_ratio']<=1.12 and e['path_separation']>=.08):
                    f=probe(c,'defaultFITstar',seed,options,'route_baseline_gui');outcomes.append(f)
                    pair=dict(map=c['id'],flit_feasibility=flit,eit=e,fit=f);pairs.append(pair)
                    print('PAIR',c['id'],seed,e.get('detour_gate'),f.get('detour_gate'),flush=True)
                write(RUN/'route_baseline_gui_progress.json',dict(completed=len(outcomes),pairs=pairs,
                    strong_pairs=[p for p in pairs if p['eit'].get('detour_gate') and p['fit'].get('detour_gate')]))
                if any(p['eit'].get('detour_gate') and p['fit'].get('detour_gate') for p in pairs):
                    print('JOINT_BASELINE_CANDIDATE_READY',flush=True);raise SystemExit(0)
    print('NO_JOINT_BASELINE_GATE',flush=True)
