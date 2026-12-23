"""Update the requested local instructions from the measured, deployed candidate."""
import argparse,json
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]
ROOT=next(p for p in BASE.parents if (p/'ompl/pdt').is_dir())
p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args()
run=BASE/'runs'/a.run
read=lambda path:json.loads(path.read_text())
cfg=read(run/'config.json');selection=read(run/'selection.json')
result=read(run/'validation/final_summary.json');comparison=read(run/'validation/four_algorithm_comparison.json')
ep=selection['selected']['episode'];seed=selection['demo_seed']
model=run/'exports'/f'ep{ep:06d}.model';name='default_FLITSTAR_RULES_V2'
main_path=ROOT/'ompl/pdt/parameters/demo/visualization_demo.json'
planner_path=ROOT/f'ompl/pdt/parameters/defaults/planners/{name}.json'
main=read(main_path);planner=read(planner_path)['planner'][name]
assert planner['tensorFile']==str(model) and main['experiment']['planner']==name
context=Path(main['context'][cfg['scene']['name']]['contextFile'])
link=lambda path,label=None:f'[{label or path.name}]({path})'
lines=['## 配置：PB2','',
 f'- {link(main_path)}：`experiment.context` = `"profileB2D"`',
 f'- `visualization_demo.json`：`experiment.seed` = `{seed}`',
 f'- `visualization_demo.json`：`context.profileB2D.contextFile` = `"{context}"`；该配置对象只保留这一项。',
 f'- {link(planner_path)}：`planner.{name}.tensorFile` = `"{model}"`',
 f'- `default_FLITSTAR_RULES_V2.json`：`planner.{name}.modelInterface` = `"fuzzy_rules_ddpg_v2"`']
for key in ('initialBatchSize','numInitialCollisionChecks','initialSuboptimalityFactor','radiusFactor','rgg_eta','enablePruning'):
 lines.append(f'- `default_FLITSTAR_RULES_V2.json`：`planner.{name}.options.{key}` = `{json.dumps(planner["options"][key])}`')
lines += [f'- 配套元数据：{link(Path(str(model)+".json"))}；必须与模型一起保留。','',
 f'配置文件：{link(context)}。',
 '',f'本次训练 768 回合，选第 {ep} 回合；训练预算 `0.4` 秒，演示和四算法比较预算 `3.0` 秒。`initialBatchSize` 是首批样本数，后续模型输出 B 仍为 `20～200`。规划器键名保留 V2，实际加载 V3 权重。',
 '',f'独立短预算检查 {result["independent_successes"]}/{result["independent_total"]} 成功、所有返回路径有效；全面性能优势验证结果为 `{result["full_advantage_verified"]}`，实际画面待用户验收。真实四算法数据和未达目标见 {link(run/"RESULTS.md")}。','']
path=ROOT/'visualization/model.md';text=path.read_text()
start=text.index('## 配置：PB2');end=text.index('## FLIT 可视化公共配置',start)
text=text[:start]+'\n'.join(lines)+'\n'+text[end:]
header=(f'当前入口已切换至 PB2 V3（训练 768 回合，选择第 {ep} 回合），待用户验收。全面领先三个基线的目标验证结果为 `{result["full_advantage_verified"]}`，详情见 {link(run/"RESULTS.md")}。PA2 已验收模型及 PC2、PD2、PB2 V2 历史模型均保留。下面按文件、字段和值列出使用配置。')
text=header+'\n\n'+text[text.index('## 配置：PA2'):]
for scene,old_run in [('PA2','pa2_rules_v2'),('PC2','pc2_rules_v2'),('PD2','pd2_rules_v2')]:
 start=text.index('## 配置：'+scene);end=text.index('\n## ',start+1)
 section=text[start:end]
 if 'options.rgg_eta' not in section:
  old_options=read(BASE/'runs'/old_run/'config.json')['planner']
  additions=[]
  for key in ('radiusFactor','rgg_eta','enablePruning'):
   additions.append(f'- `default_FLITSTAR_RULES_V2.json`：`planner.{name}.options.{key}` = `{json.dumps(old_options[key])}`')
  additions.append(f'- `default_FLITSTAR_RULES_V2.json`：删除 `planner.{name}.options.initialSuboptimalityFactor`（使用该历史模型的默认无穷大）。')
  section=section.replace('- 配套元数据：','\n'.join(additions)+'\n- 配套元数据：')
  text=text[:start]+section+text[end:]
start=text.index('## 试验：使用与训练不同的规划器参数');end=text.index('## EIT / FIT / RRT CONNECT',start)
trial=['## 试验：使用与训练不同的规划器参数','',
 f'- {link(planner_path)}：`planner.{name}.allowPlannerParameterOverrides` = `{json.dumps(planner.get("allowPlannerParameterOverrides",False))}`（与 `options` 同级）。',
 '- 允许修改 `options.initialBatchSize`、`numInitialCollisionChecks`、`radiusFactor`、`enablePruning`、`rgg_eta`、`initialSuboptimalityFactor`。启动会打印与训练值不同的参数，并使用请求值运行。',
 '- 当前值见 PB2 清单；其他配置训练初始批次仍为 `20`，请按所选模型的清单填写。`initialSuboptimalityFactor` 为首解前搜索优先级参数，有限值必须不小于1；旧 V2 模型的默认值为无穷大，恢复旧模型时需删除此项。',
 '- 恢复某配置的已验证配置：执行下文对应的自动切换命令。脚本同时恢复模型、初始批次、碰撞检查数及搜索参数，并保留试验开关的当前状态；需要严格一致性检查时，先恢复模型元数据中的训练参数，再设为 `false`。',
 '', '该开关仅放开上述规划器参数的训练值一致性检查。地图、维度、模型格式、校验和及推理模式约束仍生效。试验参数不保证原来的性能；修改后重启可视化即可，无需修改模型元数据。','']
text=text[:start]+'\n'.join(trial)+'\n'+text[end:]
text=text.replace('# PB2\npython3 visualization/training/v2/deploy.py --run pb2_rules_v2',
 f'# PB2 V3\npython3 visualization/training/v2/deploy.py --run {run.name}\n# 恢复原 PB2 V2\npython3 visualization/training/v2/deploy.py --run pb2_rules_v2')
text=text.replace('三个算法已通过 PA2 可视化兼容检查，四配置的全部算法组合尚未逐一验收。',
 'PB2 已完成四算法同图的50种子原生比较，FLIT 已通过实际步进与可视化数据线程检查；四配置的全部算法画面仍待用户逐一验收。普通 RRTConnect 只求首解，不保证出现后续 cost 下降；EIT/FIT 的下降幅度也由实际搜索决定。')
text=text.replace('上面各配置列出的是训练配置，试验参数可按下一节修改。',
 '上面各配置列出的是已验证的使用配置；PB2 的训练值和部署覆盖另见 RESULTS.md，试验参数可按下一节修改。')
text=text.replace('按对应配置修改 `tensorFile`；','按对应配置逐项修改模型和规划器参数，或执行下文的自动切换命令；')
path.write_text(text)
vpath=ROOT/'visualization/Visual_train.md';original=vpath.read_text()
marker='## 12. PB2 V3：首解质量与速度联合训练'
if marker in original:original=original[:original.index(marker)].rstrip()+'\n'
notice='> 最新 PB2 训练要求与执行结果见第12节：性能和真实可视化共同评估。前文“效率仅作辅助、不组织外部比较”属于V2历史方案。'
if notice not in original:
 first,rest=original.split('\n',1);original=first+'\n\n'+notice+'\n'+rest
summary=[marker,'',
 '本节落实用户后续明确提出的性能比较要求：在保留真实 B/K 和规则可视化的同时，追求 FLIT 首解时间、首解质量与达到同等质量时间的优势。它更新前文“效率仅作辅助、不组织外部比较”的历史范围；不改变其他配置历史结果。',
 '',f'- 实验：`{run.name}`，独立初始化 Actor/Critic/replay，完成768回合，选第{ep}回合，演示种子{seed}。',
 '- 原配置参数保持一致；训练0.4秒，原生比较和幅度检查3秒，50个独立种子在锁定选模后运行。',
 '- 保留原3维G/L/I、两个27规则TSK控制器、B/ψK输出范围和显示样式。增加早期质量奖励，并使用有限的首解前搜索优先级；不能把搜索参数调整的收益全部归因于模型。',
 f'- 训练参数：`{json.dumps(cfg["planner"])}`；部署覆盖：`{json.dumps(result["runtime_overrides"])}`。',
 f'- 独立短预算稳定性：{result["independent_successes"]}/{result["independent_total"]}；所有返回路径有效；其他配置及原PB2 V2模型未改写。',
 f'- 实际回放 B 跨度 {result["visual"]["B_span"]}，ψK 范围 {result["visual"]["psi_range"]}；请求K范围 {result["visual"]["requested_K_range"]}。真实观测重建规则权重与动作通过。',
 f'- 原有可视化目标逐项检查：`{json.dumps(result["visual_target_checks"],ensure_ascii=False)}`。',
 f'- 相对三个基线的全部性能优势：`{result["full_advantage_verified"]}`；全部性能及幅度目标同时验证：`{result["all_requested_targets_verified"]}`。未通过的目标如实保留，不能以训练完成代替验收。',
 '- 普通RRTConnect保持其非anytime行为；未增加重启、额外平滑、延迟首解或伪造cost跳变。',
 '- 已检查实际步进、数据线程与真实快照分析图；未自动验收桌面GUI窗口，最终画面由用户验收。',
 '',f'完整训练记录、三组试训取舍、独立比较和消融见 {link(run/"RESULTS.md")}；简明使用配置见 {link(path)}。','']
vpath.write_text(original.rstrip()+'\n\n'+'\n'.join(summary))
print(path);print(vpath)
