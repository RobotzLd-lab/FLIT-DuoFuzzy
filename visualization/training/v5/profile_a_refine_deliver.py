"""Package a repeatedly validated deployment demonstration."""
import copy
import json
import shutil
import subprocess
from pathlib import Path
import profile_a_refine as r
from map_search import ROOT, BASE, BUILD, read, write, sha

LABELS=['flit','eit','fit','rrtconnect']
DISPLAY_LABELS=['flit','fit','eit','rrtconnect']


def main():
    proof=read(r.RUN/'verification.json');assert proof['all_passed']
    chosen=proof['candidate'];c=chosen['map'];s=c['scene'];window=chosen['window'];seed=chosen['seed']
    out=r.RUN/'delivery';out.mkdir(exist_ok=True)
    shutil.copy2(r.RUN/'maps'/c['id']/'context.json',out/'deployment_context.json')
    model=out/'flit.model';shutil.copy2(r.MODEL,model)
    meta=read(Path(str(r.MODEL)+'.json'))
    meta['source_training_scene']=meta['scene'];meta['source_geometry_sha256']=meta.get('geometry_sha256')
    meta['scene']=copy.deepcopy(s);meta['scene']['objective']='PathLength'
    meta['geometry_sha256']=sha(out/'deployment_context.json')
    meta['version']='pa2_v4_frozen_transfer'
    meta['provenance']=dict(source_model=str(r.MODEL),source_sha256=sha(r.MODEL),
        unchanged_policy_weights=True,trained_on_this_map=False,
        role='Frozen PROFILE_A policy, alternate deployment; no additional training')
    write(Path(str(model)+'.json'),meta);assert sha(model)==sha(r.MODEL)
    cfg=read(r.OLD/'config.json');scene=copy.deepcopy(s);scene['objective']='PathLength'
    path=c['reference']['path']
    req=dict(scene=scene,planner=cfg['planner'],mode='geometry',seed=220020,
        native_context_config=str(out/'deployment_context.json'),probe_states=path,
        probe_motions=list(zip(path,path[1:]))+[[path[0],path[-1]]])
    validation=json.loads(subprocess.run([str(BASE/'build/pa2_worker')],input=json.dumps(req)+'\n',
        capture_output=True,text=True,check=True).stdout)
    assert all(validation['states']) and all(validation['motions'][:-1]) and not validation['motions'][-1]
    write(out/'geometry_validation.json',dict(reference=c['reference'],validation=validation))
    configs=[]
    for label,planner in zip(LABELS,r.ds.PLANNERS):
        src=next((r.RUN/'validation'/c['id']).glob(planner+'_s%d_repeat0_*/config.json'%seed))
        demo=read(src);demo['experiment']={k:v for k,v in demo['experiment'].items() if not k.startswith('compatibility')}
        demo['experiment'].update(executable='visualization',replayFactor=.01)
        demo['context']={r.NAME:{'contextFile':str(out/'deployment_context.json')}}
        if planner==r.ds.FLIT:demo['planner'][planner]['tensorFile']=str(model)
        p=out/'demo'/(label+'.json');write(p,demo);configs.append(p)
    timing={label:[x['rows'][i]['first_time'] for x in proof['repetitions']] for i,label in enumerate(LABELS)}
    lines=['# PA2 演示使用说明','',
        '当前展示目标：按有效首解排序 FLIT > FIT > EIT > RRTC；有解优于无解，首解越早越好。',
        f'四个算法使用同一地图、seed `{seed}`、{window} 秒规划展示窗口；播放倍率 0.01。打开窗口后点击 Play。',
        f'使用修订后的配置。','']
    for label in DISPLAY_LABELS:
        lines += ['## '+label.upper(),'','```bash','cd /home/hu/ws_fuzzy/ompl/pdt/build-fuzzy',
            './bin/visualization -c '+str(out/'demo'/(label+'.json')),'```','']
    lines += ['## 五次复测结果','','| 算法 | 首解规划时间 |','| --- | --- |']
    for label in DISPLAY_LABELS:
        values=timing[label]
        solved=[v for v in values if v is not None]
        t=f'{window} 秒内无解' if not solved else ('%.4f 秒'%solved[0] if len(solved)==1 else '%.4f–%.4f 秒'%(min(solved),max(solved)))
        if solved and len(solved)<len(values):t+=f'（{len(solved)}/{len(values)} 次有解，其余在窗口内无解）'
        lines += [f'| {label.upper()} | {t} |']
    lines += ['',
        '五轮均逐轮满足目标排序；表中范围汇总不同轮次，因此 FIT/EIT 的范围端点可能重叠。',
        'FLIT 使用此前 PA2 训练得到的第 128 回合模型，权重未改，本次没有重新训练；新地图部署元数据单独保存。B/K 仍参与真实规划。',
        '算法实现、基线参数、界面样式和 PB2 配置均保留。新命令使用独立配置，旧版 PROFILE_A 命令仍可复现旧地图。',
        '这是筛选地图与种子后的演示结果，不代表所有种子的性能。计时会随机器负载波动；无解仅指展示窗口内无解。',
        '无解时 Cost 为 inf、下方 cost 图为空。最后一帧的 Time 可能略小于展示时间上限。','',
        '[验证记录](training/runs/pa2_v4_screen/verification.json)']
    # Preserve the previous guide before installing the new copy/paste commands.
    guide=ROOT/'visualization/PA2use.md'
    backup=out/'previous_PA2use.md'
    if not backup.exists():shutil.copy2(guide,backup)
    (out/'PA2use.md').write_text('\n'.join(lines)+'\n')
    protected=read(BASE/'runs/pa2_v3_screen/protected_sha256.json')
    assert all(sha(Path(p))==h for p,h in protected.items())
    oldlock=read(r.OLD/'demo_selection_lock.json')['artifacts']
    assert all(sha(Path(p))==h for p,h in oldlock.items())
    write(out/'manifest.json',dict(seed=seed,window=window,timing=timing,
        model_sha256=sha(model),retrained=False,previous_delivery_unchanged=True,profile_b_protected_files_unchanged=True,
        artifacts={str(p):sha(p) for p in configs+[model,Path(str(model)+'.json'),out/'deployment_context.json']}))
    write(out/'final_verification.json',proof)
    for name in ['ui_capture.cpp','ui_capture.so']:
        shutil.copy2(r.OLD/name,out/name)
    report=['# PA2 排序演示','',
        '按用户最新要求，采用首解表现 FLIT > FIT > EIT > RRTC 作为选例标准。原先要求 EIT/RRTC 均无解的筛选目标已被替代。',
        f'seed {seed}、统一展示窗口 {window} 秒；其余几何及四算法选项不变。',
        '复用此前训练的 PROFILE_A 模型，权重不变，未在新宽度上重新训练。仅新建部署元数据以明确新地图与来源；不把此次迁移测试表述为新的训练成果。','',
        '## 实测','',f'五次首解时间：`{timing}`。None 表示窗口内无解。',
        '原始数据和独立规则重算记录见上级 verification.json；所有显示解经过原生碰撞检查，几何参考路线与直连碰撞另见 geometry_validation.json。',
        '算法、基线参数、可视化源码及二进制未改；上一版 PROFILE_A 部署及 PROFILE_B 保护文件的一致性检查通过。',
        '当前地图和 seed 经过筛选，仅作演示，不代表无偏性能评价；实际时间会随运行环境波动。',
        'FLIT、FIT、EIT 均在窗口内出解，RRTC 更晚出解或无解；逐次复测均检查完整的四算法首解表现顺序。','',
        '## 复现','',
        '运行本目录 PA2use.md 中四个独立命令。旧版说明备份在 previous_PA2use.md。',
        '实际 EGL 图形窗口检查记录见 ui_checks/verification.json；它不等同于用户桌面人工验收。']
    (out/'RESULTS.md').write_text('\n'.join(report)+'\n')
    plot(out,proof)
    print('PACKAGED',out,flush=True)


def plot(out,proof):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    c=proof['candidate'];s=c['map']['scene'];window=c['window']
    rows=proof['repetitions'][0]['rows'];ordered=[0,2,1,3]
    fig,axes=plt.subplots(2,2,figsize=(9,9))
    for ax,i in zip(axes.flat,ordered):
        row=rows[i];label=LABELS[i].upper()
        ax.plot(*s['start'],'go',ms=6);ax.plot(*s['goal'],'r*',ms=10)
        if row['events']:
            path=row['events'][-1]['path'];ax.plot([p[0] for p in path],[p[1] for p in path],color='purple',lw=2)
            title='%s: first solution %.4f s'%(label,row['first_time'])
        else:title='%s: no solution by %.2f s'%(label,window)
        ax.set(xlim=(-.5,.5),ylim=(-.5,.5),aspect='equal',xticks=[],yticks=[],title=title)
    fig.suptitle('Seed %d; actual paths at %.2f s'%(c['seed'],window),fontsize=12,y=.99)
    fig.tight_layout(rect=(0,0,1,.95),h_pad=2,w_pad=2)
    fig.savefig(out/'selected_paths.png',dpi=180);plt.close(fig)


if __name__=='__main__':main()
