"""Finalize local PROFILE_D delivery after independent first-cost and GUI image review."""
import shutil,statistics
from pathlib import Path
import profile_d_trained as t
from map_search import BASE,ROOT,read,write,sha

def main():
 t.setup();out=t.RUN/'delivery';proof=read(out/'final_verification.json');ui=read(out/'ui_checks/verification.json');audit=read(t.RUN/'first_solution_audit.json')
 assert proof['all_passed'] and len(proof['repetitions'])==5 and audit['all_passed'] and len(audit['runs'])==20
 assert all(t.g.gate(r['rows'],t.WINDOW) for r in proof['repetitions'])
 assert ui['image_review_complete'] and ui['all_windows_passed'] and len(ui['runs'])==4
 protected=read(t.RUN/'protected_sha256.json');assert all(sha(Path(p))==h for p,h in protected.items())
 progress=read(t.RUN/'progress.json');assert progress['episode']==128 and all(x['actor']>0 for x in progress['updates'].values())
 assert sha(t.MODEL)!=sha(t.RUN/'exports/ep000000.model')
 root=ROOT/'visualization';rel=str(t.RUN.relative_to(root));guide=(out/'PD2use.md').read_text().replace('(first_solution_paths.png)',f'({rel}/delivery/first_solution_paths.png)').replace('(../verification.json)',f'({rel}/verification.json)')
 if (root/'PD2use.md').exists() and not (t.RUN/'previous_PD2use.md').exists():shutil.copy2(root/'PD2use.md',t.RUN/'previous_PD2use.md')
 (root/'PD2use.md').write_text(guide)
 c=proof['candidate'];rows=proof['repetitions'];names=['FLIT','EIT','FIT','RRTC'];lines=['| 算法 | 首解时间（秒，五轮范围） | 首解 cost |','| --- | --- | --- |']
 for i in [0,2,1,3]:
  times=[r['rows'][i]['first_time'] for r in rows];costs=[r['rows'][i]['first_cost'] for r in rows];assert len(set(costs))==1
  lines.append('| %s | %.4f–%.4f | %.4f |'%(names[i],min(times),max(times),costs[0]))
 header='''# PD2 当前演示：首解同时更快、cost 更低（2026-11-23）

用户新增要求：FLIT 第一条有效路径的 cost 就必须低于 FIT/EIT/RRTC 的首解 cost，不能用后续优化代替。

已完成 128 回合独立训练，使用第 128 回合模型。五轮实际数据线程联合复测，每轮均满足首解顺序 **FLIT > FIT > EIT > RRTC**，且 FLIT 首解 cost 低于其余三种算法。四算法均在窗口内出解：

'''+ '\n'.join(lines)+'''

EIT 本例 batchSize=75（原 100），FIT 保留自适应批次，RRTC 保留原 maxEdgeLength。FLIT 初始批次为 1、initialSuboptimalityFactor=1.0。首解质量奖励权重 5，后续改善权重 0.2；两个控制器各完成 1536 次 critic 更新、1472 次 actor 更新。所有 20 条轨迹均独立核对了最早有限 cost 的帧，之前的帧全部无解，并根据首条路径坐标重算长度，未替换为优化后的路径。

B 的实际序列包含 140→159→146→153→125，ψK 与实际 K 持续变化，规则输出重算通过。0.5 s 阶段 B 跨度为 19，曾按 ≥15 且相对跨度 ≥10% 接受；最终 0.8 s 窗口的五轮轨迹按原始 B 跨度 ≥30 门槛重新检查通过，没有改变 B 的显示值。0.3 s 窗口先扩展为 0.5 s 以包含 RRTC 首解；0.5 s 五轮数据线程通过，但软件渲染窗口中 RRTC 尚未出解，因此统一扩展至 0.8 s 并复测，原检查证据保留在 delivery_500ms。调整单独记录在 final_acceptance.json，没有修改模型输出或显示值。扩展窗口的独立验证程序只把等待上限由 30 秒改为 50 秒，生产二进制及规划计时不变。

四个实际 EGL 窗口及截图审阅通过，保留原算法名/cost 图、规则面板和可视化样式；不等同于用户桌面人工验收。PROFILE_B/PROFILE_A/PROFILE_C 交付文件和生产二进制的保护校验通过。此为明确地图、种子与配置的演示案例，时间会随负载变化。

'''+f'- 复制运行：[PD2use.md](PD2use.md)。\n- 第一轮真实首解路径：[first_solution_paths.png]({rel}/delivery/first_solution_paths.png)。\n- 完整证据：[RESULTS.md]({rel}/delivery/RESULTS.md)。\n\n'
 for name in ['v2d.md','model.md']:
  p=root/name;old=p.read_text()
  if not old.startswith(header.splitlines()[0]):
   shutil.copy2(p,t.RUN/('previous_'+name));p.write_text(header+old)
 for name in ['first_solution_audit.json','final_acceptance.json']:shutil.copy2(t.RUN/name,out/name)
 training=dict(episodes=128,selected_episode=128,training_updates=progress['updates'],trained_model_sha256=sha(t.MODEL),untrained_model_sha256=sha(t.RUN/'exports/ep000000.model'),fresh_actors_critics_replay=True,model_weights_changed=True,development=read(t.RUN/'development/ep000128/summary.json'),status='128_episode_training_and_selected_demo_verified')
 write(t.RUN/'training_complete.json',training)
 source_dir=t.RUN/'source_snapshot';source_dir.mkdir(exist_ok=True)
 sources=list(Path(__file__).parent.glob('profile_d_*.py'))+[BASE/'v2/train.py',BASE/'v2/objective.py',BASE/'v2/rules.py',Path(__file__).parent/'variant_search.py',Path(__file__).parent/'map_search.py',Path(__file__).parent/'profile_a_verify.py']
 sources=[p.resolve() for p in sources]
 for p in sources:
  dest=source_dir/p.relative_to(BASE);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
 write(t.RUN/'source_manifest.json',dict(files={str(p.resolve()):sha(p) for p in sources}))
 manifest=read(out/'manifest.json')
 for p in [out/'PD2use.md',out/'RESULTS.md',out/'first_solution_audit.json',out/'final_acceptance.json',out/'geometry_validation.json',out/'reward_contract.json',out/'ui_checks/verification.json',out/'ui_checks/image_review.json',out/'ui_capture.cpp',out/'ui_capture.so',t.RUN/'extended_check/visualization_compatibility.cpp',t.RUN/'extended_check/bin/visualization_compatibility_check',t.RUN/'extended_check/change.json',root/'PD2use.md']:
  manifest['artifacts'][str(p)]=sha(p)
 for p in (out/'ui_checks').glob('*.png'):manifest['artifacts'][str(p)]=sha(p)
 manifest.update(actual_egl_windows_reviewed=True,all_first_costs_independently_checked=True,protected_file_count=len(protected));write(out/'manifest.json',manifest)
 write(t.RUN/'WORK_STATUS.json',dict(phase='complete',training_episodes=128,selected_episode=128,seed=c['seed'],window=c['window'],joint_first_time_and_cost_all_five_passed=True,first_cost_audit_all_20_passed=True,ui_all_four_reviewed=True))
 write(t.g.RUN/'WORK_STATUS.json',dict(phase='complete',selected_map='g13',selected_seed=c['seed'],training_run=str(t.RUN),eit_batch_size=75,delivery=str(out)))
 write(t.RUN/'delivery_complete.json',dict(complete=True,manifest=str(out/'manifest.json'),source_manifest=str(t.RUN/'source_manifest.json'),protected_files_unchanged=True,usage=str(root/'PD2use.md')))
 print('COMPLETE',root/'PD2use.md')

if __name__=='__main__':main()
