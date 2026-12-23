"""Compare optional post-solution snapshot granularity without changing search."""
import copy
import json
import statistics
import subprocess
from pathlib import Path

ROOT=Path('/home/hu/ws_fuzzy')
RUN=ROOT/'visualization/training/runs/pb2_display_smoothing_v1'
SOURCE=ROOT/'visualization/training/runs/pb2_variant_v6_r093_pilot1/demo/flit.json'
BUILD=ROOT/'ompl/pdt/build-fuzzy'


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2)+'\n')


def measure(mode,rep):
    out=RUN/'comparison'/f'{mode}_{rep}'
    cfg=json.loads(SOURCE.read_text());e=cfg['experiment']
    e.update(executable='visualization_compatibility_check',compatibilityFrames=30000,
        compatibilityTimeSeconds=.23,precomputePlanningTimeSeconds=.23,
        compatibilityOutput=str(out/'trace.json'))
    if mode=='fine':
        e['learnedStepsPerFrameAfterFirstSolution']=1
    save(out/'config.json',cfg)
    done=subprocess.run([str(BUILD/'bin/visualization_compatibility_check'),'-c',str(out/'config.json')],
        cwd=BUILD,capture_output=True,text=True,timeout=60)
    (out/'check.log').write_text(done.stdout+done.stderr)
    assert done.returncode==0,done.stdout[-2000:]+done.stderr[-1000:]
    data=json.loads((out/'trace.json').read_text());assert data['valid']
    frames=data['frames'];events=[f for f in frames if 'solution_path' in f]
    first=events[0]
    prefix=[{k:v for k,v in f.items() if k not in ['time','duration']} for f in frames
            if f['iteration']<=first['iteration']]
    within=[f for f in frames if f['time']<=.2]
    after=[f for f in within if f['time']>first['time']]
    # Count only recorded graph/neighbor/controller changes, not Time or Iteration.
    signatures=lambda f:tuple(f[k] for k in ['forward_edges','reverse_edges','batch_id','K_calls','B_calls','cost'])
    changes=[first];last=signatures(first)
    for f in after:
        sig=signatures(f)
        if sig!=last:
            changes.append(f);last=sig
    change_gaps=[b['time']-a['time'] for a,b in zip(changes,changes[1:])]
    summary=dict(mode=mode,repeat=rep,first_time=first['time'],first_iteration=first['iteration'],
        first_cost=first['cost'],first_path=first['solution_path'],frames_to_02=len(within),
        post_first_frames=len(after),visible_state_changes=len(changes)-1,
        max_post_first_frame_ms=max(f['duration'] for f in after)*1000,
        max_post_first_change_gap_ms=max(change_gaps)*1000,
        median_post_first_change_gap_ms=statistics.median(change_gaps)*1000,
        cost_at_02=within[-1]['cost'],valid=True)
    save(out/'summary.json',summary)
    print('MEASURE',mode,rep,json.dumps(summary),flush=True)
    return summary,prefix


def main():
    results=[];expected=None
    for rep in range(4):
        for mode in (['original','fine'] if rep%2==0 else ['fine','original']):
            row,prefix=measure(mode,rep)
            if expected is None:
                expected=prefix
            assert prefix==expected,'Pre-first-solution search snapshots changed'
            assert row['first_cost']==.8052485298165992
            results.append(row)
            save(RUN/'comparison.json',dict(results=results,pre_first_snapshots_identical=True))
    for mode in ['original','fine']:
        rows=[r for r in results if r['mode']==mode]
        print('SUMMARY',mode,{k:statistics.median(r[k] for r in rows) for k in [
            'first_time','post_first_frames','visible_state_changes','max_post_first_frame_ms',
            'max_post_first_change_gap_ms','median_post_first_change_gap_ms','cost_at_02']},flush=True)


if __name__=='__main__':
    main()
