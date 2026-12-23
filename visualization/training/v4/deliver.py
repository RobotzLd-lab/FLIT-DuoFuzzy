"""Freeze selected models/configurations and write reviewable training results."""
import copy,json,shutil,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1]
sys.path[:0]=[str(BASE.parent),str(ROOT)]
from training.v3.compare import read,write,sha
RUN=BASE/'runs/pb2_rules_v4_probe5';FIRST=BASE/'runs/pb2_rules_v4_first';NAME='default_FLITSTAR_RULES_V2'
final=read(RUN/'final_validation/summary.json')
assert final['all_user_direction_gates_passed']
roles={'flit':NAME,'eit':'defaultEITstar','fit':'defaultFITstar','rrtconnect':'defaultRRTConnect'}
labels={'flit':'FLIT fuzzy V4','eit':'EIT*','fit':'FIT*','rrtconnect':'RRT-Connect'}
demo=RUN/'demo';demo.mkdir(exist_ok=True)
configs={};records={}
for role,planner in roles.items():
 case=final['reports'][planner];record=case['runs'][0];folder=Path(record['folder'])
 cfg=read(folder/'config.json');cfg['experiment']['maxIterations']=240000
 for key in ['compatibilityFrames','compatibilityOutput','compatibilityTimeSeconds','snapshotOutput']:
  cfg['experiment'].pop(key,None)
 cfg['context']['profileB2D']={'contextFile':str(RUN/'deployment_context.json')}
 cfg['planner'][planner]['report']['name']=labels[role]
 write(demo/f'{role}.json',cfg);configs[role]=str(demo/f'{role}.json')
 records[role]=dict(planner=planner,seed=case['seed'],options=cfg['planner'][planner]['options'],
  model=str(RUN/'exports/ep000128.model') if role=='flit' else None,
  first_time_range=case['first_time_range'],first_cost=record['first_cost'],
  representative_trace=str(folder/'trace.json'),representative_events=record['events'],
  direction_passes=5,numeric_margin_passes=sum(case.get('passes',[True]*5)))
launcher='''#!/usr/bin/env bash
set -euo pipefail
pb2_demo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
pb2_demo_root="$pb2_demo_dir"
while [[ ! -d "$pb2_demo_root/ompl/pdt" ]]; do pb2_demo_root="$(dirname -- "$pb2_demo_root")"; done
case "${1:-flit}" in flit|eit|fit|rrtconnect) pb2_demo_role="${1:-flit}" ;; *) printf 'Usage: %s {flit|eit|fit|rrtconnect}\\n' "$0" >&2; exit 2 ;; esac
cd "$pb2_demo_root/ompl/pdt/build-fuzzy"
exec ./bin/visualization -c "$pb2_demo_dir/$pb2_demo_role.json"
'''
(demo/'run.sh').write_text(launcher);(demo/'run.sh').chmod(0o755)
lock=dict(episode=128,model=str(RUN/'exports/ep000128.model'),model_sha256=sha(RUN/'exports/ep000128.model'),
 model_metadata_sha256=sha(RUN/'exports/ep000128.model.json'),map_sha256=sha(RUN/'deployment_context.json'),
 configurations={k:dict(path=v,sha256=sha(v)) for k,v in configs.items()},records=records,
 validation=str(RUN/'final_validation/summary.json'),numeric_margin_limitation=final['numeric_margin_limitation'],
 all_user_direction_gates_passed=True,all_initial_numeric_margins_passed=False,
 scope='selected illustrative cases on the same fixed map; different algorithm seeds; no general statistical superiority claim',
 actual_window_acceptance='pending: X11 display connection unavailable; data-thread/snapshot validation passed',shared_entry_changed=False)
write(RUN/'demo_selection_lock.json',lock)
training_selection=RUN/'training_selection.json'
if not training_selection.exists():shutil.copy2(RUN/'selection.json',training_selection)
selection=read(training_selection);selection.update(selected=read(RUN/'development/ep000128/summary.json'),demo_seed=130064,
 selection_scope='selected demonstration; actual GUI data-thread first cost, B/K response and repeated four-planner direction gates',
 demo_selection_lock=str(RUN/'demo_selection_lock.json'))
write(RUN/'selection.json',selection)
rep=final['reports'][NAME]['runs'][0]
visibility_note='B=162→108→107 passes the numerical gate, but the second change is only 1; repeated clearly visible B changes and actual window appearance remain unaccepted.'
lock.update(full_visual_goal_completed=False,B_visibility_note=visibility_note)
write(RUN/'demo_selection_lock.json',lock)
write(RUN/'candidate_review.json',dict(rep,episode=128,model=lock['model'],model_sha256=lock['model_sha256'],trace=records['flit']['representative_trace'],candidate_only=True,B_visibility_note=visibility_note))
write(RUN/'delivery_status.json',dict(training_finished=True,total_episodes=384,selected_episode=128,
 FLIT_window_gate_passes=5,FLIT_repetitions=5,four_algorithm_direction_gates_passed=True,
 all_initial_numeric_margins_passed=False,full_visual_goal_completed=False,B_visibility_note=visibility_note,actual_window_acceptance=lock['actual_window_acceptance'],shared_demo_modified=False))
# Freeze the code that implements the delivered optional playback/time plot.
paths=[ROOT/'ompl/pdt/src/visualization/src/base_visualizer.cpp',ROOT/'ompl/pdt/src/visualization/src/interactive_visualizer.cpp',
 ROOT/'ompl/pdt/test/visualization_compatibility.cpp',ROOT/'ompl/pdt/src/experiments/CMakeLists.txt']
paths+=list((BASE/'v4').glob('*.py'))
identities={}
for path in paths:
 dest=RUN/'delivery_source_snapshot'/path.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(path.read_bytes());identities[str(path.relative_to(ROOT))]=sha(path)
for path in [ROOT/'ompl/pdt/build-fuzzy/bin/visualization',ROOT/'ompl/pdt/build-fuzzy/bin/visualization_compatibility_check',BASE/'build/pa2_worker']:
 identities[str(path.relative_to(ROOT))]=sha(path)
write(RUN/'delivery_identity.json',identities)
lines=['# PB2 V4 训练与演示选例结果','', '日期：2026-11-17。两组独立试训各 192 回合，共 384 回合；选定第二组第 128 回合。',
'', '**已找到通过数值短窗口筛选的实验候选；B 多次变化的清晰度、初始时间间隔门槛和实际窗口验收仍有缺口。** 四算法首解顺序和 EIT/FIT 下降已在数据线程复现。共享默认入口仍保持 V3；本次使用 `demo/` 下四份独立配置。',
'', '## 训练','',
'第一组 `pb2_rules_v4_first`：固定首批 20、B 初始先验 55。第二组 `pb2_rules_v4_probe5`：固定探测首批 5、B 初始先验 130。两组使用独立 Actor/Critic/经验池和各自实际观测的隶属度校准，不将差异单独归因于首批大小。原始 G/L/I、每分支 27 条 TSK 规则、B=20～200 和 ψK=1～6 均保留。',
'', '每回合原生有效规划预算 0.8 秒，连续时间折扣半衰期 0.08 秒。`first_solution_v4` 主要奖励首次有效解的时间与质量联合效用，降低后续改善和终止质量的相对权重；没有变化奖励。奖励分段可加性、代表轨迹排序、1000 个输入的 C++/NumPy 一致性和非零梯度均通过。',
'', '| 试验 | 检查点 | 首解时间中位数/s | 首解 cost 中位数 | 平均回报 |','| --- | ---: | ---: | ---: | ---: |']
for run in [FIRST,RUN]:
 for path in sorted((run/'development').glob('*/summary.json')):
  d=read(path);lines.append(f"| {run.name} | {d['episode']} | {d['median_first_time']:.5f} | {d['median_first_cost']:.6f} | {d['mean_J']:.5f} |")
lines+=['', '以上是关闭探索的 8 个开发种子，说明平均效果尚未达到普遍低 cost 首解。最终交付是按用户要求选择的演示案例，不是全面领先的统计结论。',
'', '## 四算法锁定案例','', '| 算法 | 种子 | 首解时间范围/s（5次） | 首解 cost | 0.15 秒内的过程 |','| --- | ---: | --- | ---: | --- |']
for role,record in records.items():
 t=record['first_time_range'];events=record['representative_events'];story='实际 B/K 控制，首解已经接近参考路径' if role=='flit' else ('首解后保持原路径' if role=='rrtconnect' else ' → '.join(f"{e['cost']:.4f}@{e['time']:.4f}s" for e in events))
 lines.append(f"| {labels[role]} | {record['seed']} | {t[0]:.5f}～{t[1]:.5f} | {record['first_cost']:.6f} | {story} |")
lines+=['', '四种算法使用完全相同的固定障碍、边界、起终点和碰撞分辨率 5e-6。先测量同种子配置；EIT/FIT 后续选择了不同种子，不能称为同一随机采样轨迹。EIT 使用真实支持的 `batchSize=100`、`radiusFactor=1.001`、`numInitialCollisionChecks=31`；FIT/RRTConnect 保持保存的默认算法参数。全部参数和配置校验值见 `demo_selection_lock.json`。',
'', f"FLIT 同一前 0.15 秒轨迹：B 实际提交 `{rep['B_values']}`，B 跨度 `{rep['B_span']}`，ψK 跨度 `{rep['psi_span']:.6f}`，请求 K 有 `{rep['distinct_requested_K']}` 个不同值；规则权重重构误差 `{rep['rule_reconstruction_error']:.3g}`。模型不含探索噪声。5/5 重复通过联合首解质量、B 实际提交、ψK 观测响应与请求 K 动态门槛。所有显示改善路径通过同一碰撞条件检查。",
'', '**B 展示限制：** 162→108 是清楚的大幅变化，但 108→107 仅变化 1。虽然满足“至少三种实际批次数、跨度至少 30”的数值筛选条件，仍不能直接宣称“多次变化均清楚可见”。`full_visual_goal_completed=false` 保留此未完成项，不能只靠慢放把小变化报成明显变化。',
'', '首解顺序、质量差和下降方向在每算法 5 次数据线程重复中均成立：FLIT 首解早于其他算法、首解 cost 更低；EIT/FIT 在 0.15 秒前真实下降；普通 RRTConnect 不优化。最保守地将 5 次中最慢 FLIT 和最快基线比较，仍保持首解顺序。',
'', '**数值限制：** EIT 最紧时间差为 0.009914 秒，FLIT 相对提前 14.021%。原先暂定的 ≥0.01 秒且 ≥15% 间隔有 4/5 次通过，因此 `all_data_gates_passed` 和 `all_initial_numeric_margins_passed` 保持 false，没有把它们改写成全部通过。固定地图、真实路径质量、0.15 秒内的 B/K 动态与改善事件门槛均未放宽。',
'', '## 实际展示管线与录制','',
'计时包含数据线程中的 setup 与当前帧原生搜索开销，包含 FLIT 观测、推理和规则权重计算，排除快照/绘制。四种算法的工厂构造、地图/模型文件加载、clear/问题重绑及种子设置都在该 GUI 计时边界之外，没有只对 FLIT 扣除必要计算。训练 worker 的构建/setup 边界和 Python/IPC 排除方式另记在配置与逐回合数据中，不将其时间作为最终 GUI 对比。所有上述首解和控制事件均来自同一条实际 GUI 数据线程轨迹。连续 solve、训练 worker 与 GUI 的轨迹不同，因此没有混配它们的数据。早期按固定帧数测量时 EIT/FIT 未覆盖 0.15 秒的记录仅为诊断；最终检查均按真实规划时间采集至至少 0.16 秒。',
'', '独立演示配置启用规划时间横轴、统一 cost 范围 `[0.82,1.4]`、统一 Replay Factor 0.01、规划时间 0.15 秒自动暂停，以及预计算至 0.16 秒。播放在任意时刻只显示已经完成的快照；t=0 仅显示地图和起终点；无解阶段曲线留空；倒退/重播重建已有曲线，不泄露后续 cost。`maxIterations=240000` 保留，录制截止由规划时间控制。',
'', '**窗口验收状态：** 可视化程序与数据线程检查已编译通过；本环境连接 X11 显示 `:0`、`:1024`、`:1025` 均失败，因此没有声称已验收实际窗口。请在有桌面的环境按下面的独立配置逐一启动，最终画面由用户验收与手动拼接。',
'', '```bash','cd /home/hu/ws_fuzzy',
'bash visualization/training/runs/pb2_rules_v4_probe5/demo/run.sh flit',
'# 关闭当前窗口，再依次运行：',
'bash visualization/training/runs/pb2_rules_v4_probe5/demo/run.sh eit',
'bash visualization/training/runs/pb2_rules_v4_probe5/demo/run.sh fit',
'bash visualization/training/runs/pb2_rules_v4_probe5/demo/run.sh rrtconnect','```',
'', '每次保持同样的 800×800 窗口与视角，开始录屏后点击 **Play**。0.01 倍速把前 0.15 秒规划过程播放约 15 秒，结束自动暂停；再次点击 Play 可重播。四段素材按各自 Play 的 t=0 对齐，由用户手动拼接。实际机器负载会影响规划耗时，请先查看 Time/Cost 和动态是否仍符合表中过程；没有隐藏解、添加延迟或放宽碰撞检查来固定结果。',
'', '## 修复、身份和旧产物','',
'- 队列弹出后使用已释放引用的问题已修复，正式 CMake 已整合 `learned_flit_queue_check`。隔离错误版本重现 ASan heap-use-after-free，修复版通过；仅关闭 LeakSanitizer，内存访问检查始终开启。日志在第一组 `diagnostics/queue_asan_{regression,fixed}.log`。',
'- 两组第 192 回合的 B/K 各有 3008 次 Actor、3072 次 Critic 更新；参数差值、经验池大小、模型哈希和旧产物核对见各自 `training_audit.json`。',
'- 训练代码与内核冻结在 `source_snapshot/`；最终展示代码及二进制身份见 `delivery_source_snapshot/`、`delivery_identity.json`。所有历史模型、地图和共享默认配置已保留。',
'- `exports/ep000128.model` 必须与 `exports/ep000128.model.json` 配套使用。`checkpoints/` 可恢复训练；`training_selection.json` 保留纯训练评分的原选择，第 128 回合演示选择另有明确记录。',
'- 未开展新的无偏统计优势证明。本次不要求将挑出的单例推广到所有种子。',
'', '图件：[开发评估曲线](pilot_learning.png)、[候选 0.15 秒控制轨迹](candidate_controls_015.png)、[四算法选例曲线](four_algorithm_cases_015.png)。它们展示真实数据线程记录，不能替代实际窗口验收。']
(RUN/'RESULTS.md').write_text('\n'.join(lines)+'\n')
extra=RUN/'clear_B_screen/summary.json'
if extra.exists():
 extra_rows=read(extra)
 with (RUN/'RESULTS.md').open('a') as output:
  output.write(f'\n## 追加 B 清晰度检查\n\n额外串行检查 {len(extra_rows)} 个实际 GUI 数据线程案例（第 128/192 回合，各 64 个新种子）。没有找到同时保持低首解 cost、早期首解和至少两次 B 跳变 ≥10 的更强案例。完整成功与失败记录在 `clear_B_screen/`，没有删去未达标结果。当前 B 展示清晰度缺口保留，不能宣称完整视觉目标已经完成。\n\n')
  output.write('下一项可验证的改进是对首解前、优质首解后及后续近优状态分别进行经验分层，检查 B 后件与隶属度是否仍把优质首解后的动作平均到 100 左右；以独立新配置试训并与本轮同种子关闭探索轨迹对照。探索阶段曾出现低首解 cost 和更明显 B 变化，尚不足以证明学习策略已经掌握它。无需先无条件扩大到 768 回合。\n')
write(RUN/'WORK_STATUS.json',dict(phase='training_and_bounded_case_screening_complete',
 trained_episodes=384,selected_experimental_episode=128,
 completed=['queue fix verification','two independent pilots','policy/update/geometry audits','90 initial GUI cases','20 selected-algorithm repetitions','128 additional visibility cases','standalone config checks','build and playback/time-axis implementation'],
 remaining=['B repeated changes are not all clearly large','EIT original 10ms/15pct margin passed 4 of 5','actual OpenGL window inspection unavailable through X11'],
 full_visual_goal_completed=False,active_training=False))
(demo/'RECORDING.md').write_text('\n'.join(lines[lines.index('## 四算法锁定案例'):])+'\n')
# Preserve repository documentation before updating its established file/field/value format.
backup=RUN/'before_documentation';backup.mkdir(exist_ok=True)
for path in [ROOT/'visualization/model.md',ROOT/'visualization/v2d.md']:
 if not (backup/path.name).exists():shutil.copy2(path,backup/path.name)
model_doc=ROOT/'visualization/model.md';text=model_doc.read_text();marker='## PB2 V4 独立演示配置（2026-11-17）'
notice='> 新增 PB2 V4 实验候选及四算法独立运行配置，见本文末尾的“PB2 V4 独立演示配置”。B 多次变化的清晰度和实际窗口仍待验收，完整视觉目标尚未完成。'
if notice not in text:text=notice+'\n\n'+text
if marker in text:text=text[:text.index(marker)].rstrip()+'\n'
text+='\n'+marker+'\n\n'
text+='已训练两组各 192 回合，选定 `pb2_rules_v4_probe5` 第 128 回合作为实验候选。FLIT 短窗口数值门槛 5/5；四算法首解顺序及 EIT/FIT 下降方向各 5/5。B=162→108→107，第二次变化仅 1，仍有展示清晰度缺口。EIT 最紧领先约 9.9 ms/14%，暂定 10 ms/15% 间隔有 4/5 通过。已验证数据线程/快照，实际窗口尚未验收。详见 [RESULTS.md]('+str(RUN/'RESULTS.md')+')。\n\n'
text+='共享 `visualization_demo.json` 继续保持原 V3；以下独立配置已包含各自完整参数，无需修改共享默认文件。\n\n'
for role,record in records.items():
 path=demo/f'{role}.json';planner=record['planner']
 text+=f'- [{role}.json]({path})：`experiment.planner` = `"{planner}"`；`experiment.seed` = `{record["seed"]}`。\n'
text+=f'- 四份配置：`context.profileB2D.contextFile` = `"{RUN / "deployment_context.json"}"`。\n'
text+=f'- `flit.json`：`planner.{NAME}.tensorFile` = `"{RUN / "exports/ep000128.model"}"`；配套元数据为同路径加 `.json`。\n'
text+=f'- `flit.json`：`planner.{NAME}.modelInterface` = `"fuzzy_rules_ddpg_v2"`；`options.initialBatchSize` = `5`；`options.numInitialCollisionChecks` = `15`；`options.rgg_eta` = `1.001`；`options.radiusFactor` = `1.001`；`options.initialSuboptimalityFactor` = `1.0`；`options.enablePruning` = `true`。\n'
text+='- `eit.json`：`planner.defaultEITstar.options.batchSize` = `100`；`radiusFactor` = `1.001`；`numInitialCollisionChecks` = `31`。FIT/RRTConnect 算法参数保持各自保存的默认值。\n'
text+='- 四份配置：`experiment.maxIterations` = `240000`；`demoPlanningWindowSeconds` = `0.15`；`precomputePlanningTimeSeconds` = `0.16`；`plotCostAgainstTime` = `true`；`costPlotTimeMax` = `0.15`；`costPlotRange` = `[0.82,1.4]`；`replayFactor` = `0.01`。\n\n'
text+='启动（每次一条，关闭窗口后换下一种算法）：\n\n```bash\ncd /home/hu/ws_fuzzy\n'
for role in roles:text+=f'bash visualization/training/runs/pb2_rules_v4_probe5/demo/run.sh {role}\n'
text+='```\n\n开始录屏后点击 Play，约 15 秒后暂停。用户分别录制并手动拼接；四算法种子不同，地图完全相同。共享入口未改动；若需重新恢复原 V3 配置，可执行 `python3 visualization/training/v2/deploy.py --run pb2_rules_v3_balanced`。\n'
model_doc.write_text(text)
plan=ROOT/'visualization/v2d.md';text=plan.read_text();notice='> 执行更新（2026-11-17）：已完成两组各 192 回合训练，选择 PB2 V4 probe5 第 128 回合。实际结果、未达数值间隔及独立录制配置见 [RESULTS.md](training/runs/pb2_rules_v4_probe5/RESULTS.md) 和 [model.md](model.md)。下文保留执行前计划及历史状态；不再将第 5 节的“尚未训练”视为当前状态。'
if notice not in text:text=text.replace('更新时间：2026-11-17。','更新时间：2026-11-17。\n\n'+notice,1)
plan.write_text(text)
print('DELIVERED',lock['episode'],configs,'window acceptance pending',flush=True)
