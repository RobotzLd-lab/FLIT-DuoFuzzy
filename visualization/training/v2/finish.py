"""Review actual playback, lock a model, then validate and deploy a chosen run."""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
import torch

BASE=Path(__file__).resolve().parents[1]
ROOT=next(p for p in BASE.parents if (p/'ompl/pdt').is_dir() and (p/'ddpg_training').is_dir())
sys.path[:0]=[str(BASE.parent),str(ROOT)]
from training.v2.deploy import pipeline,deploy
from training.v2.write_report import analyze,report,guide
from training.train import write,sha

env=dict(os.environ)
env['PYTHONPATH']=os.pathsep.join([str(ROOT/'paper_training/.deps'),str(BASE.parent),str(ROOT)])
env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')


def execute(command,log):
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('w') as stream:
        subprocess.run([str(c) for c in command],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)


def visual_review(run,pilot=False):
    cfg=json.loads((run/'config.json').read_text())
    candidates=[json.loads(p.read_text()) for p in sorted((run/'development').glob('ep*/summary.json'))]
    eligible=[]
    for c in candidates:
        if c['episode']<=64 or c['successes']<cfg['experiment']['min_development_successes'] or not all(r['valid'] for r in c['runs']):continue
        state=torch.load(run/'checkpoints'/('ep%06d.pt'%c['episode']),weights_only=False)
        if all(state['agents'][k]['actor_updates']>0 for k in ('B','K')):eligible.append(c)
        del state
    if not eligible:raise RuntimeError('No trained planning-qualified candidates')
    floor=max(c['mean_quality'] for c in eligible)*cfg['experiment']['quality_floor_fraction']
    eligible=[c for c in eligible if c['mean_quality']>=floor]
    eligible.sort(key=lambda c:(c['demo_gate'],c['response_score'],c['mean_quality']),reverse=True)
    destination=run/('pilot_visual_review' if pilot else 'visual_review')
    destination.mkdir(exist_ok=True)
    chosen=None;chosen_key=None;reviews=[]
    skipped=[]
    for candidate_index,c in enumerate(eligible):
        ep=c['episode'];model=run/'exports'/('ep%06d.model'%ep)
        for seed in cfg['experiment'].get('demo_seed_candidates',[cfg['experiment']['preferred_demo_seed']]):
            temporary=destination/'working'
            path=pipeline(run,ep,seed,temporary,cfg['experiment'].get('visual_review_frames',2400))
            log=destination/('ep%06d_seed%d.log'%(ep,seed))
            execute([ROOT/'ompl/pdt/build-fuzzy/bin/learned_flit_visualization_check','-c',path],log)
            visual=analyze(temporary/'demo_snapshots.json',model)
            visual.update(episode=ep,seed=seed,model_sha256=sha(model))
            reviews.append(visual)
            # Compare only planning-qualified models and development seeds.
            # Real playback gates precede the off-line response score.
            key=(visual['demo_targets_met'],visual['structural_visual_checks'],c['demo_gate'],
                 c['response_score'],min(visual['B_span']/40,2),
                 min(visual['first_solution_frame']/40,1),
                 min(visual['snapshot_rule_reconstruction']['K']['max_weight_span'],1),
                 c['mean_quality'])
            if chosen_key is None or key>chosen_key:
                chosen_key=key;chosen=(c,seed,visual)
                shutil.copy2(temporary/'demo_snapshots.json',destination/'selected_snapshots.json')
            print('VISUAL_REVIEW',run.name,ep,seed,'B_span',visual['B_span'],
                  'B_calls',visual['B_calls'],'gate',visual['demo_targets_met'],flush=True)
        # Once a real-playback pass is found, lower development prefixes cannot
        # outrank it under the recorded lexicographic key. Still inspect every
        # seed of that candidate, and do not prune candidates tied on the prefix.
        remaining=eligible[candidate_index+1:]
        if chosen[2]['demo_targets_met'] and all(
            (item['demo_gate'],item['response_score']) < (chosen[0]['demo_gate'],chosen[0]['response_score'])
            for item in remaining):
            skipped=[dict(episode=item['episode'],reason='cannot outrank actual-playback-pass candidate under the recorded selection key') for item in remaining]
            break
    shutil.rmtree(destination/'working')
    c,seed,visual=chosen
    assert visual['structural_visual_checks']
    write(destination/'review.json',dict(candidates=reviews,selected=visual,quality_floor=floor,
        planning_qualified_episodes=[item['episode'] for item in eligible],
        skipped_by_selection_bound=skipped,
        criterion='planning validity and 97% quality floor, real playback targets, development response, actual B response, visible pre/post-solution coverage capped at 40 frames, rule response',
        no_independent_seeds_used=True))
    if pilot:
        review=json.loads((run/'pilot_review.json').read_text())
        review.update(actual_playback_review=visual,status='reviewed_continue_to_768',
            reason='Both actors updated; valid planning and real state/rule response. Continue configured schedule; final visual targets assessed after training.')
        write(run/'pilot_review.json',review)
        return
    selection=json.loads((run/'selection.json').read_text())
    selection.update(selected=c,demo_seed=seed,quality_floor=floor,
        visual_selection_reason='Selected among valid checkpoints within 97% best development quality; prioritize actual playback B span, multiple batches, K response, visible pre/post-solution states and reconstructed rule participation. No training reward for delay or variation.',
        real_visualization_selection=visual,independent_seeds_not_used_for_selection=True)
    write(run/'selection.json',selection)
    completion=json.loads((run/'training_complete.json').read_text())
    completion.setdefault('automatic_development_selection',completion['selected_episode'])
    completion.update(selected_episode=c['episode'],selected=c,demo_seed=seed,
                      status='visually_selected_pending_independent_validation')
    write(run/'training_complete.json',completion)
    out=run/'validation';out.mkdir(exist_ok=True)
    shutil.copy2(destination/'selected_snapshots.json',out/'demo_snapshots.json')
    pipeline(run,c['episode'],seed,out)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',default='pa2_rules_v2')
    parser.add_argument('--sequence',action='store_true',help='Prepare, train, review and deliver PC2, PD2, PB2 in order')
    parser.add_argument('--pilot-review',action='store_true')
    parser.add_argument('--after-visual-review',action='store_true')
    parser.add_argument('--review-only',action='store_true',help='Prepare actual playback selection for inspection before holdout evaluation')
    args=parser.parse_args()
    if args.sequence:
        for scene,name in [('PC2','pc2_rules_v2'),('PD2','pd2_rules_v2'),('PB2','pb2_rules_v2')]:
            run=BASE/'runs'/name;run.mkdir(parents=True,exist_ok=True)
            if (run/'delivery_complete.json').exists():
                print('ALREADY_READY',name,flush=True);continue
            print('SCENE_START',scene,flush=True)
            if not (run/'scene.json').exists():
                execute([sys.executable,BASE/'probe.py','--scene',scene,'--run',name],run/'probe.log')
            if not (run/'preflight/validation.json').exists():
                execute([sys.executable,BASE/'v2/preflight.py','--scene',scene,'--run',name],run/'preflight.log')
            if not (run/'pilot_review.json').exists():
                command=[BASE/'v2/run.sh','--scene',scene,'--run',name,'--stop-after','128']
                if (run/'config.json').exists():command.append('--resume')
                execute(command,run/'pilot.log')
            review=json.loads((run/'pilot_review.json').read_text())
            if review.get('status')!='reviewed_continue_to_768':
                visual_review(run,True)
            if not (run/'training_complete.json').exists():
                execute([BASE/'v2/run.sh','--scene',scene,'--run',name,'--stop-after','768','--resume'],run/'formal.log')
            execute([sys.executable,BASE/'v2/finish.py','--run',name],run/'finish.log')
            print('SCENE_READY',scene,flush=True)
        print('ALL_THREE_READY_FOR_USER_ACCEPTANCE',flush=True)
        return
    run=BASE/'runs'/args.run
    if run.name=='pa2_rules_v2':
        raise RuntimeError('Accepted PA2 run is preserved; use deploy.py --run pa2_rules_v2 to restore its demo')
    if args.pilot_review:
        visual_review(run,True);return
    complete=json.loads((run/'training_complete.json').read_text())
    assert complete['episodes']==768
    if not args.after_visual_review:visual_review(run)
    if args.review_only:return
    out=run/'validation'
    execute([sys.executable,BASE/'v2/validate.py','--run',args.run],out/'validate.log')
    execute([ROOT/'ompl/pdt/build-fuzzy/bin/visualization_compatibility_check','-c',out/'demo_pipeline.json'],out/'compatibility.log')
    execute([sys.executable,BASE/'v2/plot_demo.py',out/'demo_snapshots.json','--output',out/'demo_controls.png',
             '--scene',json.loads((run/'scene.json').read_text())['scene']],out/'plot.log')
    result=report(run)
    deploy(run);guide()
    write(run/'delivery_complete.json',dict(status='trained_validated_prepared_for_user_acceptance',
        episodes=768,selected_episode=result['selected_episode'],user_visual_acceptance='pending',
        final_summary=str(out/'final_summary.json'),live_GUI_inspected=False))
    completion=json.loads((run/'training_complete.json').read_text())
    completion.update(status='trained_validated_prepared_for_user_acceptance',
                      independent_successes=result['independent_evaluation']['successes'],
                      user_visual_acceptance='pending')
    write(run/'training_complete.json',completion)
    print('DELIVERY_READY',run.name,flush=True)


if __name__=='__main__':main()
