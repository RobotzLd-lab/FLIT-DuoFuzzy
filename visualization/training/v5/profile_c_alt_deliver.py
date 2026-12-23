"""Package a validated alternate demo, retaining model provenance and old deliveries."""
import copy
import json
import shutil
import subprocess
from pathlib import Path
import profile_c_alt as variant
variant.setup()
d=variant.d
from map_search import BASE,ROOT,read,write,sha

LABELS=['flit','eit','fit','rrtconnect']
ORDER=[0,2,1,3]


def main():
    proof=read(d.RUN/'verification.json');assert proof['all_passed']
    c=proof['candidate'];scene=c['map']['scene'];seed=c['seed'];window=c['window']
    out=d.RUN/'delivery';out.mkdir(exist_ok=True)
    source=Path(c['model']);model=out/'flit.model';shutil.copy2(source,model)
    shutil.copy2(d.RUN/'maps'/c['map']['id']/'context.json',out/'deployment_context.json')
    meta=read(Path(str(source)+'.json'));meta['source_training_scene']=meta['scene']
    meta['source_geometry_sha256']=meta.get('geometry_sha256')
    same_geometry=meta.get('scene') == scene
    meta['scene']=copy.deepcopy(scene);meta['scene']['objective']='PathLength'
    meta['geometry_sha256']=sha(out/'deployment_context.json');meta['version']='pc2_alt_v4_frozen_deployment'
    meta['provenance']=dict(source_model=str(source),source_sha256=sha(source),unchanged_policy_weights=True,
        same_training_geometry=same_geometry,new_training_performed=False,
        role='Previously trained PROFILE_C model, explicit selected-map deployment')
    write(Path(str(model)+'.json'),meta);assert sha(model)==sha(source)
    path=c['map']['reference']['path'];native_scene=copy.deepcopy(scene);native_scene['objective']='PathLength'
    req=dict(scene=native_scene,planner=meta['planner'],mode='geometry',seed=230020,
        native_context_config=str(out/'deployment_context.json'),probe_states=path,
        probe_motions=list(zip(path,path[1:]))+[[path[0],path[-1]]])
    result=json.loads(subprocess.run([str(BASE/'build/pa2_worker')],input=json.dumps(req)+'\n',capture_output=True,text=True,check=True).stdout)
    assert all(result['states']) and all(result['motions'][:-1]) and not result['motions'][-1]
    write(out/'geometry_validation.json',dict(reference=c['map']['reference'],validation=result))
    configs=[]
    for label,planner in zip(LABELS,d.ds.PLANNERS):
        src=next((d.RUN/'validation'/c['map']['id']).glob(planner+'_s%d_repeat0_*/config.json'%seed))
        cfg=read(src);cfg['experiment']={k:v for k,v in cfg['experiment'].items() if not k.startswith('compatibility')}
        cfg['experiment'].update(executable='visualization',replayFactor=.01)
        cfg['context']={d.NAME:{'contextFile':str(out/'deployment_context.json')}}
        if planner==d.ds.FLIT:cfg['planner'][planner]['tensorFile']=str(model)
        dst=out/'demo'/(label+'.json');write(dst,cfg);configs.append(dst)
    times={label:[x['rows'][i]['first_time'] for x in proof['repetitions']] for i,label in enumerate(LABELS)}
    guide=['# PC2 演示使用说明','',
        '目标：按有效首解表现 FLIT > FIT > EIT > RRTC；有解优于无解，首解越早越好。',
        f'四算法共同使用地图 `{c["map"]["id"]}`、seed `{seed}`、前 `{window} s` 规划窗口，播放倍率 `0.01`。打开窗口后点击 Play。',
        f'使用已验证的配置。','']
    for i in ORDER:
        label=LABELS[i];guide+=['## '+label.upper(),'','```bash','cd /home/hu/ws_fuzzy/ompl/pdt/build-fuzzy',
            './bin/visualization -c '+str(out/'demo'/(label+'.json')),'```','']
    guide+=['## 五轮实际数据线程复测','','| 算法 | 首解规划时间 |','| --- | --- |']
    for i in ORDER:
        label=LABELS[i];values=times[label];solved=[v for v in values if v is not None]
        desc=f'{window} 秒内无解' if not solved else ('%.4f 秒'%solved[0] if len(solved)==1 else '%.4f–%.4f 秒'%(min(solved),max(solved)))
        if solved and len(solved)<5:desc+=f'（{len(solved)}/5 轮有解，其余窗口内无解）'
        guide += [f'| {label.upper()} | {desc} |']
    guide += ['',
        '五轮均逐轮检查完整排序。范围汇总不同轮次，不应把不同轮次的端点当作同一轮比较。',
        f'FLIT 复用 PROFILE_C 已训练模型第 {meta["episode"]} 回合，权重未改，本次未重新训练；新部署元数据明确记录了原训练地图和当前地图。',
        'FLIT 图例中的 default_FLITSTAR_RULES_V2 是沿用的共享接口名称；本命令实际加载的是 PROFILE_C 模型和 alternateProfileC2D 地图。',
        'B/K 参与真实采样与邻居查询，规则权重及动作独立重算通过。算法实现、基线参数、可视化样式以及已交付 PROFILE_B/PROFILE_A 配置保持不变。',
        '这是经过地图与 seed 筛选的演示案例，不代表普遍性能结论。时间会随机器负载波动；无解只表示本次展示窗口内无解。',
        '无解时 Cost 显示 inf、下方 cost 图为空；最后一帧 Time 可略小于窗口上限。',
        '实际 EGL 窗口检查另见 ui_checks/verification.json，不等同于用户桌面人工验收。','',
        '[验证记录](../verification.json) · [地图与实际路径](selected_paths.png)']
    (out/'PC2use.md').write_text('\n'.join(guide)+'\n')
    protected=read(d.RUN/'protected_sha256.json');assert all(sha(Path(p))==h for p,h in protected.items())
    write(out/'manifest.json',dict(seed=seed,window=window,map=c['map']['id'],model_sha256=sha(model),
        timing=times,retrained=False,all_protected_files_unchanged=True,
        artifacts={str(p):sha(p) for p in configs+[model,Path(str(model)+'.json'),out/'deployment_context.json']}))
    write(out/'final_verification.json',proof)
    for name in ['ui_capture.cpp','ui_capture.so']:shutil.copy2(d.PROFILE_A/name,out/name)
    plot(out,proof)
    (out/'RESULTS.md').write_text('# PC2 首解排序演示\n\n'+
        f'地图 {c["map"]["id"]}，seed {seed}，窗口 {window} s。五轮逐轮满足 FLIT > FIT > EIT > RRTC。\n\n'+
        '复用既有 PROFILE_C 模型，未进行新训练。地图迁移情况及训练记录见 flit.model.json。\n\n'+
        f'首解时间：`{times}`。None 表示展示窗口内无解。完整证据见上级 verification.json、screen/、validation/。\n\n'+
        '原生几何状态/运动检查、规则输出重算及 B 与实际样本数一致性检查通过；基线配置与已交付 PROFILE_B/PROFILE_A 保护文件一致性检查通过。\n\n'+
        'selected_paths.png 使用第一轮复测的窗口末有效路径；实际运行时间会随负载波动。此为筛选后的演示，不代表无偏统计结论。\n\n'+
        '![第一轮实际路径](selected_paths.png)\n')
    print('PACKAGED',out,flush=True)


def plot(out,proof):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    c=proof['candidate'];s=c['map']['scene'];rows=proof['repetitions'][0]['rows'];window=c['window']
    fig,axes=plt.subplots(2,2,figsize=(9,9))
    for ax,i in zip(axes.flat,ORDER):
        for obstacle in s['fixedObstacles']:
            x,y=obstacle['center'];w,h=obstacle['widths']
            ax.add_patch(Rectangle((x-w/2,y-h/2),w,h,facecolor='.76',edgecolor='.6',linewidth=.7))
        ax.plot(*s['start'],'go');ax.plot(*s['goal'],'r*',ms=10)
        row=rows[i];label=LABELS[i].upper()
        if row['events']:
            path=row['events'][-1]['path'];ax.plot([p[0] for p in path],[p[1] for p in path],color='purple',lw=2)
            title='%s: first solution %.4f s'%(label,row['first_time'])
        else:title='%s: no solution by %.2f s'%(label,window)
        ax.set(xlim=(-.5,.5),ylim=(-.5,.5),aspect='equal',xticks=[],yticks=[],title=title)
    fig.suptitle('PC2 %s, seed %d; repeat 1 paths at %.2f s'%(c['map']['id'],c['seed'],window),fontsize=12,y=.99)
    fig.tight_layout(rect=(0,0,1,.95),h_pad=2,w_pad=2);fig.savefig(out/'selected_paths.png',dpi=180);plt.close(fig)


if __name__=='__main__':main()
