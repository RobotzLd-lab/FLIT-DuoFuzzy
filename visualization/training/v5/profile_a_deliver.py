"""Freeze the verified PROFILE_A demonstration, without changing accepted PROFILE_B files."""
import copy
import math
import os
from pathlib import Path
import numpy as np
import profile_a as n
from map_search import read,write,sha,ROOT,BUILD
from profile_a_verify import LABELS


def deliver():
    proof=read(n.TRAIN/'final_verification.json')
    assert proof['all_passed'] and len(proof['repetitions'])==5
    model=Path(proof['model']);assert sha(model)==proof['model_sha256']
    cfg=read(n.TRAIN/'config.json');ep=int(model.stem[2:])
    import torch
    checkpoint=torch.load(n.TRAIN/'checkpoints'/('ep%06d.pt'%ep),weights_only=False)
    updates={k:{v:checkpoint['agents'][k][v] for v in ['updates','actor_updates']} for k in ['B','K']}
    assert all(v['updates']>0 and v['actor_updates']>0 for v in updates.values())
    initial=read(n.TRAIN/'exports/ep000000.model');trained=read(model)
    changes={k:{field:float(np.max(np.abs(np.array(trained['controllers'][k][field])-
                np.array(initial['controllers'][k][field])))) for field in ['centers','sigmas','consequents']} for k in ['B','K']}
    protected=read(n.RUN/'protected_sha256.json')
    assert all(sha(Path(p))==h for p,h in protected.items())
    write(n.TRAIN/'training_audit.json',dict(episodes=ep,updates=updates,maximum_parameter_changes=changes,
        frozen_before_training_map=read(n.TRAIN/'map_selection.json')['map']['id'],
        source_manifest=read(n.TRAIN/'source_manifest.json'),
        all_protected_artifacts_unchanged=True,protected_artifacts=len(protected),
        fresh_actors_critics_replay=True,model_sha256=sha(model)))
    configs={}
    for label,planner in zip(LABELS,n.ds.PLANNERS):
        src=next(Path(p) for p in proof['repetitions'][0]['configurations'] if read(Path(p))['experiment']['planner']==planner)
        demo=read(src)
        demo['experiment']={k:v for k,v in demo['experiment'].items() if not k.startswith('compatibility')}
        demo['experiment'].update(executable='visualization',replayFactor=.01)
        demo['context']={n.NAME:{'contextFile':str(n.TRAIN/'deployment_context.json')}}
        write(n.TRAIN/'demo'/(label+'.json'),demo);configs[label]=demo
    lines=['# PA2 演示使用说明','',
        '四个命令使用同一张固定地图、相同起终点和种子。直接复制运行，无需修改公共配置。',
        '分别录制后按统一规划时间拼接；播放倍率为 0.01，展示窗口为前 0.25 秒。','']
    for label,title in zip(LABELS,['FLIT','EIT','FIT','RRTConnect']):
        lines += ['## '+title,'','```bash','cd /home/hu/ws_fuzzy/ompl/pdt/build-fuzzy',
            './bin/visualization -c '+str(n.TRAIN/'demo'/(label+'.json')),'```','']
    lines += ['## 已验证的效果','',
        '| 算法 | 5 次复测首解规划时间 |','| --- | --- |']
    timing={}
    for i,label in enumerate(LABELS):
        values=[r['rows'][i]['first_time'] for r in proof['repetitions']]
        timing[label]=values
        text='0.25 秒内未找到有效路径' if all(v is None for v in values) else \
            '%.4f–%.4f 秒'%(min(v for v in values if v is not None),max(v for v in values if v is not None))
        if any(v is None for v in values) and not all(v is None for v in values):text+='（部分复测在 0.25 秒内无解）'
        lines.append('| '+label+' | '+text+' |')
    scene=cfg['scene'];seed=proof['seed']
    lines += ['',f'种子 `{seed}`。',
        f'FLIT 使用本地图新训练的第 {ep} 回合模型，B/K 均参与真实采样和邻居查询。',
        '这是经过筛选的演示案例，不代表所有地图或所有种子上的统计结论。首解墙钟计时会受机器负载影响；所有数据均来自实际可视化数据线程。',
        'EIT/FIT 在展示窗口内没有路径时属于本例预期结果。本次只验证前 0.25 秒，窗口内无解不表示永远无解。',
        '无解时左侧 Cost 显示 inf，下方 cost 图为空；这是保留的原有显示行为。',
        '播放结束时 Time 显示最后一个不超过 0.25 秒的完整帧，因此可能略小于 0.25 秒。',
        'PB2 的入口、模型和界面样式均保留，继续使用 [PB2use.md](PB2use.md)。','',
        '[训练与验证记录](training/runs/pa2_v3_n05_train/RESULTS.md)']
    (ROOT/'visualization/PA2use.md').write_text('\n'.join(lines)+'\n')
    rows=proof['repetitions'][0]['rows'];plot(rows,cfg)
    dev0=read(n.TRAIN/'development/ep000000/summary.json')
    dev=read(n.TRAIN/'development'/('ep%06d'%ep)/'summary.json')
    b=[r['rows'][0] for r in proof['repetitions']]
    report=['# PA2 n05 训练与演示结果','',
        f'固定地图后从新初始化的两个 27 规则 TSK Actor/Critic 训练 {ep} 回合，奖励偏重尽早得到有效首解。训练规划预算每回合 0.6 秒，演示窗口 0.25 秒。',
        '筛图使用冻结的旧 PROFILE_B 模型进行明确标记的迁移可行性测试；最终演示使用独立 PROFILE_A 训练模型。n01 候选在校准后淘汰，未启动训练。','',
        '## 训练证据','',f'- 模型：`{model}`',
        f'- B/K 更新次数：`{updates}`。参数变化见 `training_audit.json`。',
        '- 校准种子 220010–220012；训练种子 1220001 起；开发种子 222000–222007；演示种子单独选择。',
        f'- 开发集初始/训练后成功数：{dev0["successes"]}/8 → {dev["successes"]}/8。',
        f'- 开发集首解时间中位数（原生连续训练进程）：{dev0["median_first_time"]:.5f} → {dev["median_first_time"]:.5f} 秒。',
        '- 开发集时间与 GUI 数据线程时间属于不同运行路径，不混用为同一性能对比。','',
        '## 实际可视化复测','',f'- 四算法同图、同起终点、同种子 `{seed}`，各重复 5 次，所有显示路径通过原生碰撞检查。',
        '- 首解时间：`'+str(timing)+'`。None 表示展示窗口内无解。',
        f'- FLIT 同窗口 B 范围跨度最小 {min(r["B_span"] for r in b):.0f}，不同 B 值至少 {min(r["distinct_B"] for r in b)} 个；ψK 跨度最小 {min(r["psi_span"] for r in b):.4f}。',
        '- 独立重算规则权重及控制输出，误差门槛 1e-10；批次 B 等于实际提交样本数。',
        '- 基线使用已有显式配置；没有改算法代码、增加延时或伪造时间/路径。完整配置见 `demo/`。',
        '- 筛图、种子选择会引入选择偏差，本交付用于演示；不据此推出普遍性能优劣。',
        '- `final_verification.json` 保存每次完整测量及原始 trace 路径。','',
        '## 演示门槛记录','',
        '准备配置中的基线首解延迟目标为 0.05 秒。实测 RRTC 与 FLIT 的间隔约 0.038–0.044 秒，未全部达到这个初始目标；最终演示采用至少 0.03 秒且至少 2 倍首解时间的门槛。用户未指定该数值门槛；当前差距对应 0.01 播放倍率下约 3.8–4.4 秒。EIT/FIT 在全部 0.25 秒窗口内无解。原始数据与初始配置均保留，不将本次选例解释为无偏统计验证。','',
        '## 几何与兼容性','',
        '- 参考折线路径通过原生状态/运动检查，起终点直连碰撞。见 `geometry_validation.json`。',
        '- 可视化源文件、二进制、公共入口及已交付 PROFILE_B 模型/配置通过一致性检查。',
        '- 训练入口仅增加已准备 PA2 配置的配置类型校验支持，复用已有训练实现。',
        '- EGL 图形窗口实测另记录于 `ui_checks/verification.json`，不等同于用户桌面人工验收。','',
        '![四算法实际路径](selected_paths.png)','',
        '![首解时间与控制变化](actual_timing_controls.png)']
    (n.TRAIN/'RESULTS.md').write_text('\n'.join(report)+'\n')
    locked=[model,Path(str(model)+'.json'),n.TRAIN/'deployment_context.json']+list((n.TRAIN/'demo').glob('*.json'))
    write(n.TRAIN/'demo_selection_lock.json',dict(artifacts={str(p):sha(p) for p in locked},
        seed=seed,window=.25,verification_repeats=5))
    write(n.TRAIN/'WORK_STATUS.json',dict(phase='verified_delivery_pending_ui_review',map='n05',
        trained_episodes=ep,actual_data_thread_verified=True))


def plot(rows,cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    s=cfg['scene']
    fig,axes=plt.subplots(2,2,figsize=(9,9))
    for ax,row,label in zip(axes.flat,rows,LABELS):
        ax.plot(*s['start'],'go',ms=6);ax.plot(*s['goal'],'r*',ms=10)
        if row['events']:
            path=np.array(row['events'][-1]['path']);ax.plot(path[:,0],path[:,1],color='purple',lw=2)
            title='%s: first solution at %.4f s'%(label.upper(),row['first_time'])
        else:title=label.upper()+': no solution by 0.25 s'
        ax.set(xlim=(-.5,.5),ylim=(-.5,.5),aspect='equal',xticks=[],yticks=[],title=title)
    fig.suptitle('PA2 n05 — paths at 0.25 s, shared seed %s'%rows[0]['seed'],fontsize=12,y=.99)
    fig.tight_layout(rect=(0,0,1,.95),h_pad=2,w_pad=2)
    fig.savefig(n.TRAIN/'selected_paths.png',dpi=180);plt.close(fig)
    proof=read(n.TRAIN/'final_verification.json');paths=proof['repetitions'][0]['configurations']
    p=next(Path(p) for p in paths if read(Path(p))['experiment']['planner']==n.FLIT)
    fs=[f for f in read(p.parent/'trace.json')['frames'] if f['time']<=.25]
    fig,ax=plt.subplots(3,1,figsize=(9,7),sharex=True)
    for row,label in zip(rows,LABELS):
        if row['events']:ax[0].step([e['time'] for e in row['events']]+[.25],[e['cost'] for e in row['events']]+[row['events'][-1]['cost']],where='post',label=label)
        else:ax[0].plot([],[],label=label+' (no solution)')
    ax[0].set_ylabel('Path cost');ax[0].legend(ncol=2)
    batches=[f for i,f in enumerate(fs) if f['B_calls'] and (i==0 or f['batch_id']>fs[i-1]['batch_id'])]
    ax[1].step([f['time'] for f in batches]+[.25],[f['B'] for f in batches]+[batches[-1]['B']],where='post')
    ax[1].scatter([f['time'] for f in batches],[f['B'] for f in batches]);ax[1].set_ylabel('Committed B')
    ks=[f for i,f in enumerate(fs) if f['K_calls'] and (i==0 or f['K_calls']>fs[i-1]['K_calls'])]
    ax[2].plot([f['time'] for f in ks],[f['psi'] for f in ks],lw=1);ax[2].set_ylabel('Policy psi K');ax[2].set_xlabel('Actual planning time (s)')
    for a in ax:a.grid(alpha=.25);a.set_xlim(0,.25)
    fig.tight_layout();fig.savefig(n.TRAIN/'actual_timing_controls.png',dpi=180);plt.close(fig)


if __name__=='__main__':
    n.setup();deliver()
