"""Performance-led checkpoint review with actual, unchanged GUI data path."""
import argparse,copy,json,os,subprocess,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];ROOT=next(p for p in BASE.parents if (p/'ompl/pdt').is_dir())
p=argparse.ArgumentParser();p.add_argument('--run',default='pb2_rules_v3');p.add_argument('--pilot',action='store_true');a=p.parse_args()
os.environ['PB2_RUN']=a.run;sys.path[:0]=[str(BASE.parent),str(ROOT)]
from training.v3.compare import RUN,NAME,read,write,evaluate,sha
from training.v2.deploy import pipeline
from training.v2.write_report import analyze
cfg=read(RUN/'config.json');panel='pilot_native_review' if a.pilot else 'final_native_review'
candidates=[read(p) for p in sorted((RUN/'development').glob('ep*/summary.json')) if int(p.parent.name[2:])>=128]
candidates=[c for c in candidates if c['successes']>=8 and all(r['valid'] for r in c['runs'])]
quality_floor=max(c['mean_quality'] for c in candidates)*cfg['experiment']['quality_floor_fraction']
candidates=[c for c in candidates if c['mean_quality']>=quality_floor]
candidates.sort(key=lambda c:c['mean_J'],reverse=True)
seeds=cfg['experiment']['development_seeds'];baselines=[]
for planner in [NAME,'defaultEITstar','defaultFITstar','defaultRRTConnect']:
 model=BASE/'runs/pb2_rules_v2/exports/ep000320.model' if planner==NAME else None
 baselines.append(evaluate('baseline_'+planner,planner,model,seeds=seeds,panel='comparison_development'))
reviews=[]
for c in candidates:
 model=RUN/'exports'/('ep%06d.model'%c['episode'])
 s=evaluate('ep%06d'%c['episode'],model=model,seeds=seeds,panel=panel);s['training_summary']=c;reviews.append(s)
reviews.sort(key=lambda s:s['mean_early_utility'],reverse=True)
visuals=[]
best=reviews[0]['mean_early_utility']
for s in [r for r in reviews if r['mean_early_utility']>=.95*best]:
 ep=s['training_summary']['episode'];model=RUN/'exports'/('ep%06d.model'%ep)
 for seed in [98005,seeds[len(seeds)//2]]:
  folder=RUN/('pilot_visual_review' if a.pilot else 'visual_review')/f'ep{ep:06d}_seed{seed}'
  folder.mkdir(parents=True,exist_ok=True)
  path=pipeline(RUN,ep,seed,folder,2400)
  snapshot=folder/'demo_snapshots.json'
  if not snapshot.exists():
   result=subprocess.run([str(ROOT/'ompl/pdt/build-fuzzy/bin/learned_flit_visualization_check'),'-c',str(path)],capture_output=True,text=True,cwd=ROOT/'ompl/pdt/build-fuzzy',timeout=180)
   (folder/'visualization.log').write_text(result.stdout+result.stderr)
   if result.returncode:raise RuntimeError(result.stderr+result.stdout)
  v=analyze(snapshot,model);v.update(episode=ep,seed=seed,snapshot=str(snapshot),model=str(model),model_sha256=sha(model),performance=s)
  visuals.append(v);print('ACTUAL_VISUAL_REVIEW',ep,seed,'B',v['B_span'],'K',v['psi_range'],'pass',v['demo_targets_met'],flush=True)
# Keep genuine visual qualifications within 95% of the best measured early utility.
eligible=[v for v in visuals if v['structural_visual_checks'] and v['performance']['mean_early_utility']>=.95*best]
if not eligible:raise RuntimeError('No structurally valid performance-qualified playback')
for v in eligible:
 v['visual_response_score']=min(1.,v['B_span']/30.)+min(1.,(v['psi_range'][1]-v['psi_range'][0])/.8)
selected=max(eligible,key=lambda v:(v['demo_targets_met'],v['visual_response_score'],v['performance']['mean_early_utility']))
report={'selected':selected,'candidates':reviews,'visuals':visuals,'baselines':baselines,'independent_seeds_used':False,
 'development_quality_floor':quality_floor,
 'criterion':'qualify within 5% of best native early-quality utility, then prefer actual B decision/span gate and genuine B/psi response; never reward delayed solutions'}
write(RUN/('v3_pilot_review.json' if a.pilot else 'v3_final_review.json'),report)
if not a.pilot:
 winner=selected['performance']['training_summary'];old=read(RUN/'selection.json')
 old.update(selected=winner,demo_seed=selected['seed'],real_visualization_selection=selected,
            visual_selection_reason=report['criterion'],independent_seeds_not_used_for_selection=True)
 write(RUN/'selection.json',old)
print('V3_REVIEW_COMPLETE',selected['episode'],selected['seed'],selected['performance']['mean_early_utility'],flush=True)
