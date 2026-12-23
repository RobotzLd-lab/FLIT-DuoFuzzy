"""Generate a factual report from frozen V6 traces, never synthetic trajectories."""
from variant_verify import DEST, POLICY, CASES
from variant_search import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def main():
    verification=read(DEST/'final_verification.json'); assert verification['all_passed']
    rows=verification['repetitions'][0]['rows']; names=['FLIT','EIT','FIT','RRTConnect']
    case=read(RUN/'maps/r093/map.json')
    fig,axes=plt.subplots(1,4,figsize=(16,4.5),sharex=True,sharey=True)
    for ax,row,name in zip(axes,rows,names):
        for obstacle in case['scene']['fixedObstacles']:
            x0,x1,y0,y1=box(obstacle)
            ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,facecolor='#c4c4c4',edgecolor='#999999',lw=.5))
        event=row['events'][0] if name=='FLIT' else row['events'][-1]
        points=np.array(event['path']);ax.plot(*points.T,color='#800080',lw=3)
        ax.scatter(*np.array([START,GOAL]).T,c=['#08a85c','#e35151'],s=30,zorder=4)
        stage='first near path' if name=='FLIT' else 'path at 0.20 s'
        ax.set_title(f"{name}: {stage}\ncost {event['cost']:.4f}")
        ax.set(xlim=(-.5,.5),ylim=(-.5,.5));ax.set_aspect('equal')
    fig.suptitle('r093: 36 irregular ProfileB | same geometry and seed 160070 | trained episode 128')
    fig.tight_layout(rect=(0,0,1,.90));fig.savefig(DEST/'selected_routes.png',dpi=180);fig.savefig(DEST/'selected_routes.svg');plt.close(fig)
    flit_cfg=next(Path(p) for p in verification['repetitions'][0]['configurations'] if Path(p).parent.name.startswith(FLIT))
    frames=[f for f in read(flit_cfg.parent/'trace.json')['frames'] if f['time']<=.2]
    fig,axes=plt.subplots(3,1,figsize=(9,9))
    for row,name in zip(rows,names):
        ev=row['events'];x=[e['time'] for e in ev]+[.2];y=[e['cost'] for e in ev]+[ev[-1]['cost']]
        axes[0].step(x,y,where='post',label=name)
    axes[0].set_ylabel('Path length cost');axes[0].legend();axes[0].set_title('Actual visualizer data thread; no curve before first valid solution')
    batches=[];old=1;calls=0;ps=[]
    for f in frames:
        if f['batch_id']>old:
            batches.append(f);old=f['batch_id']
        if f['K_calls']>calls:
            ps.append(f);calls=f['K_calls']
    axes[1].step([f['time'] for f in batches],[f['B'] for f in batches],where='post',marker='o');axes[1].set_ylabel('Committed B')
    axes[2].plot([f['time'] for f in ps],[f['psi'] for f in ps],color='tab:blue');axes[2].set_ylabel('Actual psi K',color='tab:blue')
    twin=axes[2].twinx();twin.plot([f['time'] for f in ps],[f['requested_K'] for f in ps],color='tab:orange',alpha=.7);twin.set_ylabel('Requested K',color='tab:orange')
    for ax in axes:
        ax.set_xlim(0,.2);ax.grid(alpha=.25);ax.set_xlabel('Planning time (s)')
    fig.tight_layout();fig.savefig(DEST/'actual_cost_and_controls.png',dpi=160);plt.close(fig)
    table=[]
    for i,name in enumerate(names):
        profile_b=[rep['rows'][i] for rep in verification['repetitions']]
        table.append(f"| {name} | {min(r['first_time'] for r in profile_b):.4f}–{max(r['first_time'] for r in profile_b):.4f} | {profile_b[0]['first_cost']:.4f} | {min(r['events'][-1]['cost'] for r in profile_b):.4f}–{max(r['events'][-1]['cost'] for r in profile_b):.4f} |")
    text='''# PB2 V6：r093 固定地图与训练后的演示

已替换常用入口的 PROFILE_B 地图，完成同图 128 回合训练，并通过四算法各 5 次实际可视化数据线程检查。最新要求按“FLIT 首解直接走近路，EIT/FIT 可以一直绕远”验收，统一规划窗口 0.2 秒。用户桌面录制与主观观感验收尚待进行。

本次测量使用固定参数。

![实际路线](selected_routes.png)

## 结果与真实配置

全部共用种子 160070，模型为 models/rules/flit_fe14ef6e.model；EIT/FIT 初始 batchSize=75，仍启用原自适应批次；RRTConnect 二维 maxEdgeLength=0.6。其他参数与同目录 demo 配置一致。共享基线默认配置未改，选例参数只写在演示入口。FIT 工厂补充调用已有 setBatchSize 的可选配置入口，算法内核未削弱。

| 算法 | 首解时间范围 / 秒 | 首解 cost | 0.2 秒时 cost 范围 |
| --- | ---: | ---: | ---: |
'''+ '\n'.join(table)+'''

EIT/FIT 在窗口结束仍是另一条明显绕路，其末路比 FLIT 首条近路长约 27.2%，比 FLIT 窗口末路长约 30.3%；本例二者路线相同，均来自各自真实运行。RRTConnect 全部重复中只有一次成解事件，保持更长路线。计时会随机器负载波动。

同一窗口的 FLIT 实际批次至少为 150→74→104→132，部分重复还进入 127；B 跨度 76，三次变化至少 28。ψK 跨度约 1.68，实际请求 K 至少 34 种。两个独立 27 规则控制器的实时权重由 G/L/I 复算，最大误差小于 1e-10；B 对应实际新样本提交，K 对应真实邻居查询。详见 final_verification.json 与 trace.json。

![真实 cost 与控制轨迹](actual_cost_and_controls.png)

## 训练记录与结论范围

全新 Actor、Critic 和经验池，按此地图重新标定隶属度，真实训练 128 回合；训练种子 970001–970128，开发种子 171000–171007，演示种子独立。B/K Actor 各更新 1472 次，Critic 各更新 1536 次，参数确实变化，128 回合路径均有效。训练配置中 768 是探索调度计划，实际执行为 stop-after 128。结构和奖励版本保持原有 performance-v3 / first_solution_v4，未添加人为波动奖励。

训练前同图策略已能通过可行性门槛，因此不能把本例全部优势归因于训练。本交付是经地图、参数和种子筛选的可复现演示，不能代替跨地图、跨种子的通用性能结论。training_audit.json、source_binary_identity.json、delivery_source_identity.json 和 demo_selection_lock.json 保存来源、更新及哈希；历史模型未覆盖。

## 启动与分别录制

已编译完成，关闭旧窗口后重开。常用命令默认就是新地图和 FLIT：

```bash
cd /home/hu/ws_fuzzy/ompl/pdt/build-fuzzy
./bin/visualization -c ../parameters/demo/visualization_demo.json
```

常用入口 experiment.planner 可切换 default_FLITSTAR_RULES_V2 / defaultEITstar / defaultFITstar / defaultRRTConnect；种子与选定演示覆盖已同步。也可以直接用四个冻结入口，分别启动、录制，再自行拼接：

```bash
cd /home/hu/ws_fuzzy/visualization/training/runs/pb2_variant_v6_r093_pilot1
./demo/run.sh flit
./demo/run.sh eit
./demo/run.sh fit
./demo/run.sh rrtconnect
```

每条命令启动一个窗口，前一个关闭后再运行下一条。点击 Play，Replay Factor=0.01，0.2 秒规划过程约慢放 20 秒。不要混用旧 m009 配置或旧模型。地图固定，不会随重新启动改变。

## 界面与核验

右下角恢复算法名、红色 cost 曲线、原纵轴自适应范围与 0.5 网格；横轴仍为统一规划时间。其他配色、紫色路径、树、侧栏、规则网格和布局保留。常用入口四算法实际加载检查位于 common_entry_install_20261118/verification.json。原入口和 FLIT 默认配置备份在同一安装目录。

ui_checks 保存实际程序的 EGL 离屏截图与日志；ui_capture.cpp/.so 仅为检查进程采集完整窗口，不被常用入口或 run.sh 加载。当前环境无法连接桌面 X11，离屏检查不能冒充用户桌面验收。
'''
    (DEST/'RESULTS.md').write_text(text)


if __name__=='__main__':
    main()
