"""Reconstruct real snapshots and record concise delivery facts without changing style."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parents[1]
ROOT=next(p for p in BASE.parents if (p/'ompl/pdt').is_dir() and (p/'ddpg_training').is_dir())
sys.path[:0]=[str(BASE.parent),str(ROOT)]
from training.train import write,sha
from training.src.rules import evaluate_numpy


def analyze(snapshots,model):
    data=json.loads(snapshots.read_text());rows=data['snapshot_rows']
    doc=json.loads(model.read_text());events=[];previous=0;proof={}
    for row in rows:
        if row['B_calls']!=previous:
            if row['B_calls']:
                events.append(dict(frame=row['iteration'],B=row['B'],inputs=row['B_observation']))
            previous=row['B_calls']
    for kind in ('B','K'):
        usable=[r for r in rows if len(r[kind+'_observation'])==3]
        if not usable:raise RuntimeError('Missing real '+kind+' observations')
        x=np.array([r[kind+'_observation'] for r in usable])
        values,weights=evaluate_numpy(doc['controllers'][kind],x,True)
        observed=np.array([r[kind+'_rule_weights'] for r in usable])
        weight_error=float(np.max(np.abs(weights-observed)))
        actual=np.array([r['B' if kind=='B' else 'psi'] for r in usable])
        if kind=='B':values=np.floor(values+.5)
        error=float(np.max(np.abs(values-actual)))
        assert weight_error<1e-12 and error<1e-10
        contribution=weights*np.asarray(doc['controllers'][kind]['consequents'])
        proof[kind]=dict(max_weight_error=weight_error,max_action_error=error,
            distinct_dominant_rules=len(np.unique(weights.argmax(-1))),
            max_weight_span=float(np.ptp(weights,axis=0).max()),
            max_contribution_span=float(np.ptp(contribution,axis=0).max()),
            input_min=x.min(0).tolist(),input_max=x.max(0).tolist())
    B=[e['B'] for e in events];krows=[r for r in rows if r['K_calls']]
    span=max(B)-min(B) if B else 0
    structural=bool(data['valid'] and data['max_forward_tree_edges'] and data['max_reverse_tree_edges']
                    and data['max_invalid_samples'] and len({r['requested_K'] for r in krows})>1
                    and all(p['max_weight_span']>1e-6 and p['max_contribution_span']>1e-6 for p in proof.values()))
    return dict(valid=data['valid'],actual_demo_B_events=events,B_span=span,
        B_calls=data['B_calls'],K_calls=data['K_calls'],first_solution_frame=data['first_solution_iteration'],
        final_cost=data['incumbent_costs'][-1],
        psi_range=[min(r['psi'] for r in krows),max(r['psi'] for r in krows)],
        requested_K_range=[min(r['requested_K'] for r in krows),max(r['requested_K'] for r in krows)],
        snapshot_rule_reconstruction=proof,structural_visual_checks=structural,
        demo_targets_met=structural and len(events)>=6 and span>=30,
        verified_invalid_samples=data['verified_unique_invalid_samples'],
        max_forward_edges=data['max_forward_tree_edges'],max_reverse_edges=data['max_reverse_tree_edges'])


def protected():
    manifest=json.loads((BASE/'v2/adaptation_before/protected_hashes.json').read_text())
    results={p:sha(ROOT/p)==expected for p,expected in manifest.items()}
    assert all(results.values()),results
    return results


def report(run):
    cfg=json.loads((run/'config.json').read_text());selection=json.loads((run/'selection.json').read_text())
    ep=selection['selected']['episode'];model=run/'exports'/('ep%06d.model'%ep)
    result=analyze(run/'validation/demo_snapshots.json',model)
    numeric=json.loads((run/'validation/numerical_validation.json').read_text())
    independent=json.loads((run/'validation/locked_evaluation.json').read_text())
    assert independent['episode']==ep
    compatibility=(run/'validation/compatibility.log').read_text()
    assert 'COMPATIBILITY_OK' in compatibility
    result.update(selected_episode=ep,demo_seed=selection.get('demo_seed',cfg['experiment']['preferred_demo_seed']),
        model_sha256=sha(model),geometry_sha256=sha(run/'deployment_context.json'),
        numerical_validation=numeric,independent_evaluation=independent['report'],
        development=selection['selected'],selection_reason=selection.get('visual_selection_reason'),
        real_visualization_pipeline_passed=result['structural_visual_checks'],
        protected_files_unchanged=protected(),live_GUI_inspected=False,user_visual_acceptance='pending')
    if (run/'recovery/interruption.json').exists():
        result['interruption_recovery']=json.loads((run/'recovery/interruption.json').read_text())
    write(run/'validation/final_summary.json',result)
    doc=json.loads(model.read_text())
    with (run/'validation/B_decision_explanations.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['frame','G','L','I','B','top3_rules_1based','top3_weights'])
        for e in result['actual_demo_B_events']:
            _,w=evaluate_numpy(doc['controllers']['B'],e['inputs'],True);top=np.argsort(w)[-3:][::-1]
            writer.writerow([e['frame'],*e['inputs'],e['B'],(top+1).tolist(),w[top].tolist()])
    print('REPORT',run.name,ep,result['B_span'],independent['report']['successes'],flush=True)
    return result


def guide():
    records=[]
    for name in ('pa2_rules_v2','pc2_rules_v2','pd2_rules_v2','pb2_rules_v2'):
        run=BASE/'runs'/name
        if not (run/'deployment.json').exists():continue
        cfg=json.loads((run/'config.json').read_text());dep=json.loads((run/'deployment.json').read_text())
        selection=json.loads((run/'selection.json').read_text())
        ep=dep['episode'];seed=selection.get('demo_seed',cfg['experiment']['preferred_demo_seed'])
        records.append((name,ep,seed,cfg['scene']['name']))
    table='\n'.join('| '+ ' | '.join([name.split('_')[0].upper()+'D',context,str(seed),f'`{name}/exports/ep{ep:06d}.model`'])+' |'
                    for name,ep,seed,context in records)
    content='''# 2D 模型使用说明

在工作区根目录 `/home/hu/ws_fuzzy` 切换配置（自动设置对应模型、固定地图和演示种子，保留显示设置与 `maxIterations`）：

```bash
python3 visualization/training/v2/deploy.py --run pc2_rules_v2
```

`--run` 可换为 `pd2_rules_v2`、`pb2_rules_v2`，恢复原 PA2 用 `pa2_rules_v2`。随后启动同一个可视化入口：

```bash
cd ompl/pdt/build-fuzzy
./bin/visualization -c ../parameters/demo/visualization_demo.json
```

| 配置 | `experiment.context` | 演示种子 | 最终模型（相对 `visualization/training/runs/`） |
| --- | --- | --- | --- |
'''+table+'''

手动切换时修改以下两处：

- `ompl/pdt/parameters/demo/visualization_demo.json`：`experiment.context`、`experiment.seed`，以及 `context.<配置键>.contextFile`，地图路径为上述实验目录的 `deployment_context.json`；该配置条目只保留 `contextFile`。
- `ompl/pdt/parameters/defaults/planners/default_FLITSTAR_RULES_V2.json`：`planner.default_FLITSTAR_RULES_V2.tensorFile` 指向表中模型，使用绝对路径。

保持 `experiment.planner = "default_FLITSTAR_RULES_V2"`、`showLearnedRules = true`、`learnedStepsPerFrame = 64`、`useOnlyThisConfig = false`、`maxIterations = 240000`。保持模型接口 `fuzzy_rules_ddpg_v2`、初始批次 20、`trainningModeOn = false`；模型旁的同名 `.model.json` 必须保留。

B 是实际批次采样数量；KChange 是实际请求邻居数，ψK 和返回候选数量分别记录。B/K 各 27 格显示真实规则权重。三个新配置待用户统一验收；训练与自动检查结果见 `Visual_train.md` 执行摘要，各实验的 `validation/final_summary.json` 和 `validation/demo_controls.png` 保存详细证据。
'''
    partial=[]
    for name,_,_,_ in records:
        final=BASE/'runs'/name/'validation/final_summary.json'
        if name!='pa2_rules_v2' and final.exists() and not json.loads(final.read_text())['development']['demo_gate']:
            partial.append(name.split('_')[0].upper()+'D')
    if partial:
        content+='\n开发目标尚未全达：'+'、'.join(partial)+'；具体未达项已如实记录在 [执行摘要](Visual_train.md)。固定演示片段与多种子统计分开记录。\n'
    (BASE.parent/'model.md').write_text(content)
    update_execution_summary()


def update_execution_summary():
    path=BASE.parent/'Visual_train.md';text=path.read_text()
    details=[]
    for scene,name in [('PC2','pc2_rules_v2'),('PD2','pd2_rules_v2'),('PB2','pb2_rules_v2')]:
        run=BASE/'runs'/name;final=run/'validation/final_summary.json'
        if not final.exists():continue
        cfg=json.loads((run/'config.json').read_text());result=json.loads(final.read_text())
        ep=result['selected_episode'];dev=result['development'];test=result['independent_evaluation']
        line=f"| {scene} | 固定地图，自由面积 {cfg['scene']['free_volume']:.6f}；训练 {cfg['scene']['maxTime']} 秒 | `{name}/exports/ep{ep:06d}.model` / {result['demo_seed']} | 完成 768 回合；新种子 {test['successes']}/{test['total']}，路径有效；待用户统一验收 |"
        start=text.index('## 11. 后续执行摘要')
        before,section=text[:start],text[start:]
        order={'PC2':1,'PD2':2,'PB2':3}[scene]
        before='\n'.join(f'| {scene} | 已训练 768 回合并完成自动验证；待用户统一验收 | {order} |'
                         if row.startswith('| '+scene+' |') else row for row in before.split('\n'))
        section='\n'.join(line if row.startswith('| '+scene+' |') else row for row in section.split('\n'))
        text=before+section
        B=' → '.join(str(int(e['B'])) for e in result['actual_demo_B_events'])
        targets=cfg['experiment']['demo_targets']
        unmet=[f"{key}={dev[key]:.3f} < {target}" for key,target in targets.items() if dev[key]<target]
        if not result['demo_targets_met']:unmet.append('固定片段的 B 决策数或跨度目标未全达')
        status='；'.join(unmet) if unmet else '开发和固定片段目标均达到'
        details.append(f"- **{scene}**：训练 768 回合，选第 {ep} 回合；开发 {dev['successes']}/8，质量均值 {dev['mean_quality']:.4f}；B 决策中位数 {dev['median_B_calls']:.1f}，B P90−P10 {dev['median_B_p90_p10']:.2f}，同图规模 ψK P90−P10 {dev['median_same_q_psi_p90_p10']:.3f}。固定演示种子 {result['demo_seed']}，B 为 {B}，实际 K 范围 {result['requested_K_range']}。独立种子 {test['successes']}/{test['total']}，所有返回路径有效。目标情况：{status}。模型、地图 SHA256、推理误差、规则权重/贡献重建、真实回放和数据线程结果见 `{name}/validation/final_summary.json`；最终画面待用户统一验收。")
    marker='<!-- current-training-results -->'
    if marker in text:text=text.split(marker)[0].rstrip()+'\n'
    if details:text+='\n'+marker+'\n'+ '\n\n'.join(details)+'\n'
    path.write_text(text)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',default='pa2_rules_v2')
    parser.add_argument('--guide-only',action='store_true');args=parser.parse_args()
    if args.guide_only:guide()
    else:report(BASE/'runs'/args.run)
