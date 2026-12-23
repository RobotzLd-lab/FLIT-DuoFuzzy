"""Prepare real-pipeline checks or switch the shared demo to a validated run."""
import argparse
import copy
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in BASE.parents if (p/'ompl/pdt').is_dir() and (p/'ddpg_training').is_dir())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def visualization_context(run, cfg):
    path=run/'deployment_context.json'
    if cfg.get('profile')!='performance-v3':
        return path
    frozen=json.loads(path.read_text())
    frozen['context'][cfg['scene']['name']]['maxTime']=3.0
    visual_path=run/'visualization_context.json'
    if visual_path.exists() and json.loads(visual_path.read_text())!=frozen:
        raise RuntimeError('Frozen visualization context changed')
    if not visual_path.exists():write(visual_path,frozen)
    return visual_path


def pipeline(run, episode, seed, destination, frames=2400):
    cfg=json.loads((run/'config.json').read_text())
    model=run/'exports'/('ep%06d.model'%episode)
    context={k:v for k,v in cfg['scene'].items() if k not in ('name','free_volume')}
    context['objective']='defaultPathLength'
    frozen=dict(context={cfg['scene']['name']:context})
    path=run/'deployment_context.json'
    if path.exists() and json.loads(path.read_text())!=frozen:
        raise RuntimeError('Frozen deployment geometry changed')
    if not path.exists(): write(path,frozen)
    name='default_FLITSTAR_RULES_V2'
    planner=json.loads((ROOT/'ompl/pdt/parameters/defaults/planners'/ (name+'.json')).read_text())['planner'][name]
    planner=copy.deepcopy(planner)
    planner.update(modelInterface='fuzzy_rules_ddpg_v2',tensorFile=str(model))
    planner['options'].update({k:v for k,v in cfg['planner'].items() if k in
        ('initialBatchSize','numInitialCollisionChecks','radiusFactor','enablePruning','rgg_eta','initialSuboptimalityFactor')})
    if 'initialSuboptimalityFactor' not in cfg['planner']:
        planner['options'].pop('initialSuboptimalityFactor',None)
    if cfg.get('profile')=='performance-v3':
        planner['allowPlannerParameterOverrides']=False
        overrides=run/'deployment_options.json'
        if overrides.exists():
            planner['options'].update(json.loads(overrides.read_text()))
            planner['allowPlannerParameterOverrides']=True
    planner['report']['name']='FLIT* Fuzzy '+run.name.split('_')[0].upper()+'D '+('V3' if cfg.get('profile')=='performance-v3' else 'V2')
    main=json.loads((ROOT/'ompl/pdt/parameters/demo/visualization_demo.json').read_text())
    main['experiment'].update(planner=name,context=cfg['scene']['name'],seed=seed,
        maxIterations=frames,learnedStepsPerFrame=64,showLearnedRules=True,
        loadDefaultPlannerConfig=False,
        compatibilityFrames=frames,snapshotOutput=str(destination/'demo_snapshots.json'))
    main['planner']={name:planner}
    main['context'][cfg['scene']['name']]=dict(contextFile=str(visualization_context(run,cfg)))
    write(destination/'demo_pipeline.json',main)
    return destination/'demo_pipeline.json'


def deploy(run):
    cfg=json.loads((run/'config.json').read_text())
    selection=json.loads((run/'selection.json').read_text())
    episode=selection['selected']['episode']
    validation=json.loads((run/'validation/locked_evaluation.json').read_text())
    assert validation['episode']==episode and validation['report']['all_paths_valid']
    assert validation['report']['successes']>=22
    visual=json.loads((run/'validation/final_summary.json').read_text())
    assert visual['selected_episode']==episode and visual.get('real_visualization_pipeline_passed',run.name=='pa2_rules_v2' and visual.get('compatibility_checks_passed',False))
    seed=selection.get('demo_seed',cfg['experiment']['preferred_demo_seed'])
    model=run/'exports'/('ep%06d.model'%episode)
    if run.name!='pa2_rules_v2' and not (run/'validation/demo_pipeline.json').exists():
        pipeline(run,episode,seed,run/'validation')
    main_path=ROOT/'ompl/pdt/parameters/demo/visualization_demo.json'
    main=json.loads(main_path.read_text())
    name='default_FLITSTAR_RULES_V2'
    planner_path=ROOT/'ompl/pdt/parameters/defaults/planners'/(name+'.json')
    planner=json.loads(planner_path.read_text())
    planner['planner'][name].update(modelInterface='fuzzy_rules_ddpg_v2',tensorFile=str(model))
    planner['planner'][name]['options'].update({k:v for k,v in cfg['planner'].items() if k in
        ('initialBatchSize','numInitialCollisionChecks','radiusFactor','enablePruning','rgg_eta','initialSuboptimalityFactor')})
    if 'initialSuboptimalityFactor' not in cfg['planner']:
        planner['planner'][name]['options'].pop('initialSuboptimalityFactor',None)
    overrides=run/'deployment_options.json'
    if cfg.get('profile')=='performance-v3' and overrides.exists():
        planner['planner'][name]['options'].update(json.loads(overrides.read_text()))
        planner['planner'][name]['allowPlannerParameterOverrides']=True
    planner['planner'][name]['report']['name']='FLIT* Fuzzy '+run.name.split('_')[0].upper()+'D '+('V3' if cfg.get('profile')=='performance-v3' else 'V2')
    main['experiment'].update(planner=name,context=cfg['scene']['name'],seed=seed)
    context_path=visualization_context(run,cfg)
    main.setdefault('context',{})[cfg['scene']['name']]=dict(contextFile=str(context_path))
    write(planner_path,planner);write(main_path,main)
    if run.name=='pa2_rules_v2':
        print('RESTORED_ACCEPTED_PA2',episode,seed,flush=True)
        return
    write(run/'deployment.json',dict(episode=episode,model=str(model),context_file=str(context_path),
        demo_seed=seed,main_config_updated=True,main_maxIterations=main['experiment']['maxIterations'],
        user_visual_acceptance='pending',shared_entry=str(main_path)))
    print('DEPLOYED',run.name,episode,seed,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',default='pa2_rules_v2')
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--episode',type=int)
    parser.add_argument('--seed',type=int)
    args=parser.parse_args();run=BASE/'runs'/args.run
    if args.prepare_only:
        cfg=json.loads((run/'config.json').read_text())
        ep=args.episode or json.loads((run/'selection.json').read_text())['selected']['episode']
        seed=args.seed if args.seed is not None else cfg['experiment']['preferred_demo_seed']
        print(pipeline(run,ep,seed,run/'validation'))
    else:
        deploy(run)
