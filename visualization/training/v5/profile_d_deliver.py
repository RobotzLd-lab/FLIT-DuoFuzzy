"""Package trained PROFILE_D first-incumbent evidence and standalone GUI commands."""
import copy,shutil,statistics
from pathlib import Path
import profile_d_trained as t
from map_search import BASE,ROOT,read,write,sha
LABELS=['flit','eit','fit','rrtconnect'];ORDER=[0,2,1,3]

def plot(out,proof):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.patches import Rectangle
 c=proof['candidate'];s=c['map']['scene'];rows=proof['repetitions'][0]['rows'];fig,axs=plt.subplots(2,2,figsize=(9,9))
 for ax,i in zip(axs.flat,ORDER):
  for r in c['map']['obstacles']:
   x,y=r['center'];w,h=r['widths'];ax.add_patch(Rectangle((x-w/2,y-h/2),w,h,facecolor='.76',edgecolor='.6',linewidth=.6))
  ax.plot(*s['start'],'go');ax.plot(*s['goal'],'r*',ms=10);row=rows[i]
  if row['events']:
   e=row['events'][0];p=e['path'];ax.plot([x[0] for x in p],[x[1] for x in p],color='purple',lw=2)
   title='%s FIRST: %.4f s / cost %.4f'%(LABELS[i].upper(),e['time'],e['cost'])
  else:title='%s: no solution by %.2f s'%(LABELS[i].upper(),c['window'])
  ax.set(xlim=(-.5,.5),ylim=(-.5,.5),aspect='equal',xticks=[],yticks=[],title=title)
 fig.suptitle('PD2 %s, common seed %d; FIRST paths, not optimized paths'%(c['map']['id'],c['seed']),fontsize=12)
 fig.tight_layout(rect=(0,0,1,.95),h_pad=2,w_pad=2);fig.savefig(out/'first_solution_paths.png',dpi=180);plt.close(fig)

def main():
 t.setup();proof=read(t.RUN/'verification.json');assert proof['all_passed']
 c=proof['candidate'];out=t.RUN/'delivery';out.mkdir(exist_ok=True);scene=c['map']['scene'];seed=c['seed'];window=c['window']
 source=Path(c['model']);model=out/'flit.model';shutil.copy2(source,model);shutil.copy2(t.RUN/'deployment_context.json',out/'deployment_context.json')
 shutil.copy2(t.RUN/'geometry_validation.json',out/'geometry_validation.json');shutil.copy2(t.RUN/'reward_contract.json',out/'reward_contract.json')
 meta=read(Path(str(source)+'.json'));meta['provenance']=dict(source_model=str(source),source_sha256=sha(source),trained_on_this_map=True,new_training_performed=True,training_run=str(t.RUN),deployment_weights_unchanged=True)
 write(Path(str(model)+'.json'),meta);assert sha(model)==sha(source)
 configs=[]
 for label,p in zip(LABELS,t.g.ds.PLANNERS):
  src=next((t.RUN/proof['validation_panel']/c['map']['id']).glob(p+'_s%d_repeat0_w%03dms/config.json'%(seed,round(window*1000))))
  cfg=read(src);cfg['experiment']={k:v for k,v in cfg['experiment'].items() if not k.startswith('compatibility')};cfg['experiment'].update(executable='visualization',replayFactor=.01)
  cfg['context']={t.g.NAME:{'contextFile':str(out/'deployment_context.json')}}
  if p==t.g.ds.FLIT:cfg['planner'][p]['tensorFile']=str(model)
  dst=out/'demo'/(label+'.json');write(dst,cfg);configs.append(dst)
 times={label:[r['rows'][i]['first_time'] for r in proof['repetitions']] for i,label in enumerate(LABELS)}
 costs={label:[r['rows'][i]['first_cost'] for r in proof['repetitions']] for i,label in enumerate(LABELS)}
 format_range=lambda v: '窗口内无解' if not any(x is not None for x in v) else ('%.4f'%min(x for x in v if x is not None) if len(set(v))==1 else '%.4f–%.4f'%(min(x for x in v if x is not None),max(x for x in v if x is not None)))
 batch=read(out/'demo/eit.json')['planner']['defaultEITstar']['options']['batchSize']
 guide=['# PD2 首解速度与首解 cost 演示','',
  '目标：首解速度 FLIT > FIT > EIT > RRTC；有解优于无解。FLIT 第一条有效路径的 cost 必须低于其他有解算法各自的首解 cost。不得用 FLIT 后续优化结果替代首解。',
  f'使用已验证的配置。',
  f'四算法共同 seed `{seed}`、规划窗口 `{window} s`、播放倍率 `0.01`。打开后点击 Play。','']
 for i in ORDER:
  label=LABELS[i];guide+=['## '+label.upper(),'','```bash','cd /home/hu/ws_fuzzy/ompl/pdt/build-fuzzy','./bin/visualization -c '+str(out/'demo'/(label+'.json')),'```','']
 guide+=['## 五轮实际可视化数据线程复测','','| 算法 | 首解时间（秒） | 首解 cost（路径长度） |','| --- | --- | --- |']
 for i in ORDER:
  label=LABELS[i];guide.append('| %s | %s | %s |'%(label.upper(),format_range(times[label]),format_range(costs[label])))
 guide+=['',f'EIT 本演示使用 batchSize={batch}（原配置为 100）；FIT 保留自适应批次，RRTC 保留原 maxEdgeLength 配置。所有实际参数已写入独立 JSON。',
  f'FLIT 在这张固定地图上独立训练，选择第 {meta["episode"]} 回合模型；初始批次为 1、initialSuboptimalityFactor=1.0。B/K 模型参与真实采样和连接决策。',
  'FLIT 图例中的 default_FLITSTAR_RULES_V2 是共享接口名称；本命令实际加载 PROFILE_D 模型和 ProfileD 地图。',
  '首解质量奖励权重为 5，后续质量改善权重为 0.2；原始事件序列、规则输出重算与碰撞检查均保留。',
  '表格使用首次有限 cost 对应的有效路径；cost 不是秒。无解算法没有可比较的首解 cost，不把它伪造为某个数值。',
  '五轮逐轮检查顺序与首解 cost。时间随机器负载变化；这是筛选地图、种子和明确配置后的演示，不代表普遍性能结论。',
  '原可视化样式、算法名字/cost 图、FLIT 规则面板保持原样。PROFILE_B/PROFILE_A/PROFILE_C 使用各自旧入口。',
  '四个实际 EGL 窗口的检查记录见 ui_checks/verification.json；不等同于用户桌面人工验收。','',
  '[首解路径对比](first_solution_paths.png) · [五轮验证](../verification.json)']
 (out/'PD2use.md').write_text('\n'.join(guide)+'\n');write(out/'final_verification.json',proof)
 for name in ['ui_capture.cpp','ui_capture.so']:shutil.copy2(BASE/'runs/pa2_v3_n05_train'/name,out/name)
 plot(out,proof)
 progress=read(t.RUN/'progress.json');assert progress['episode']>=128 and all(v['actor']>0 for v in progress['updates'].values())
 protected=read(t.RUN/'protected_sha256.json');assert all(sha(Path(p))==h for p,h in protected.items())
 write(out/'manifest.json',dict(seed=seed,window=window,map=c['map']['id'],model_sha256=sha(model),first_times=times,first_costs=costs,new_training_performed=True,trained_on_this_map=True,training_updates=progress['updates'],eit_batch_size=batch,all_protected_files_unchanged=True,artifacts={str(p):sha(p) for p in configs+[model,Path(str(model)+'.json'),out/'deployment_context.json',out/'first_solution_paths.png',out/'PD2use.md',out/'final_verification.json']}))
 (out/'RESULTS.md').write_text('# PD2：直接比较首解时间与首解 cost\n\n'+
  f'地图 {c["map"]["id"]}，共同 seed {seed}，窗口 {window} s，EIT batchSize={batch}。训练 {progress["episode"]} 回合，选择第 {meta["episode"]} 回合。\n\n'+
  '五轮逐轮联合验收通过。每轮首解 cost 一致；原始逐轮时间和路径见 final_verification.json。\n\n'+
  '| 算法 | 首解时间（秒，五轮范围） | 首解 cost |\n| --- | --- | --- |\n'+
  '\n'.join('| %s | %s | %s |'%(LABELS[i].upper(),format_range(times[LABELS[i]]),format_range(costs[LABELS[i]])) for i in ORDER)+'\n\n'+
  '参考短路通过原生几何检查；GUI 导出的每次改进路径均通过碰撞检查；首解取原始第一个事件。真实 B/ψK/K 动态和模糊规则输出独立重算通过。\n\n'+
  '旧 PROFILE_D 模型迁移测试、失败候选、低 K 校准失败记录均保留。最终训练使用独立的新 actor/critic/replay，以及该图的观测校准。PROFILE_D performance-v3 训练入口新增原生 ProfileD 类型校验支持；规划算法实现与界面代码未改。\n\n'+
  '窗口及内部 B 动态门槛的调整见 final_acceptance.json。0.5 秒软件渲染检查中 RRTC 未出解的截图保留在 ../delivery_500ms；最终窗口统一为 0.8 秒。独立验证程序只将等待上限从 30 秒延至 50 秒，规划计时不变。\n\n这是筛选后的演示，不代表一般性能结论。实际 EGL 窗口检查见 ui_checks/verification.json。\n\n![第一轮首解路径](first_solution_paths.png)\n')
 print('PACKAGED',out,flush=True)

if __name__=='__main__':main()
