"""Audit trained checkpoints and record both successful and failed map trials."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).parent))
from map_search import BASE,ROOT,RUN,read,write,sha
from plot import map_plot


def audit(run):
    cfg=read(run/'config.json');review=read(run/'pilot_review.json')
    ep=review['episodes']
    state=torch.load(run/'checkpoints'/('ep%06d.pt'%ep),map_location='cpu',weights_only=False)
    agents={k:dict(critic_updates=a['updates'],actor_updates=a['actor_updates'],replay_size=len(a['memory'])) for k,a in state['agents'].items()}
    assert all(a['actor_updates']>0 for a in agents.values())
    initial=read(run/'exports/ep000000.model');last=read(run/'exports'/('ep%06d.model'%ep))
    delta={k:float(np.max(np.abs(np.array(initial['controllers'][k]['consequents'])-np.array(last['controllers'][k]['consequents'])))) for k in ['B','K']}
    assert all(v>0 for v in delta.values())
    unchanged={p:sha(Path(p))==v for p,v in read(RUN/'protected_before.json').items()}
    assert all(unchanged.values())
    identity=read(run/'source_binary_identity.json')
    relevant={p:sha(ROOT/p)==v for p,v in identity.items() if '/v5/' not in p}
    assert all(relevant.values()),relevant
    report=dict(episodes=ep,updates=agents,maximum_consequent_change=delta,config_sha256=sha(run/'config.json'),
        geometry_sha256=sha(run/'deployment_context.json'),old_deployment_unchanged=unchanged,
        training_sources_and_binaries_match_snapshot=relevant,
        evaluation_source_sha256={name:sha(BASE/'v5'/name) for name in ['evaluate.py','screen_demo.py','finalize.py']})
    write(run/'training_audit.json',report)
    map_plot(run)
    print('AUDIT_OK',run.name,agents,flush=True)
    return report


def main():
    runs=[BASE/'runs'/name for name in ['pb2_multiroute_v5_m009_pilot1','pb2_multiroute_v5_m009_pilot2']]
    audits={r.name:audit(r) for r in runs if (r/'pilot_review.json').exists()}
    case=read(runs[0]/'map_selection.json')['candidate']
    lines=['# PB2 多路线地图筛选与固定地图训练','',
        '日期：2026-11-18。换图用于寻找更容易满足原展示要求的配置，最终验收标准保持不变。旧模型和当前主入口均未替换。','',
        '## 筛图与参考路径','',
        '生成 24 张固定配置。首轮 24 张各测 1 个种子，随后对 6 张候选各补测 4 个种子；每组包含默认 EIT/FIT/RRTConnect 及 3 组未训练的固定 B/K 诊断，共 288 个原生案例。使用显式默认基线配置，没有继承旧主入口的 EIT 减速覆盖。',
        '',f"候选配置通过可行性检查。",
        '', '这不是“其他算法永远不能找到最优”的地图：不同种子仍可能让基线快速发现短路。筛图发现的是控制参数影响首解质量的空间，最终效果必须另用实际 GUI 轨迹验证。','',
        '![固定地图与不同路线](../pb2_multiroute_v5_m009_pilot2/map_routes.png)','',
        '## 两组独立试训','',
        '| 试验 | 实际回合 | 初始 B/K 先验 | 后件随机 logit 跨度 | 状态 |',
        '| --- | ---: | --- | ---: | --- |']
    for r in runs:
        cfg=read(r/'prepared_config.json');a=audits.get(r.name)
        status='训练完成；展示仍需联合验收' if a else '未完成'
        v=r/'final_verification/summary.json'
        if v.exists() and read(v).get('all_data_gates_passed'):
            status='5 次重复数据验收通过；桌面窗口未检查'
        lines.append(f"| {r.name} | {a['episodes'] if a else '—'} | {cfg['learning']['initial_action_prior']} | {cfg['learning']['initial_consequent_logit_spread']} | {status} |")
    lines += ['', '两组均使用原 G/L/I、B/K 各 27 条 TSK 规则、原动作范围和 outcome 奖励。第二组采用配对初始化种子，重新创建 Actor/Critic/优化器/经验池，训练种子与第一组不相交。相同固定地图上的实际观测校准可以复用；没有复制任何历史模型权重。',
        '', '第一组完成 192 回合。训练后的 32 条实际 GUI 轨迹没有通过完整门槛，最大 B 跨度仅为 22；失败结果保留在第一组 trained_gui_screen。首解质量好不能替代 B 多次明显变化。','',
        '## 最终验收','',
        '展示窗口仍为规划时间前 0.15 秒。FLIT 必须同轨迹满足早期近优首解、至少 3 个不同实际提交 B、B 跨度至少 30、至少两次 B 跳变达到 10、ψK 跨度至少 0.3、实际请求 K 至少 3 种。EIT/FIT 首解较晚且 cost 较高，并在窗口内真实下降至少 2%；普通 RRTConnect 首解后保持路径。四算法使用同一固定几何、同一碰撞条件；各录制参数及种子明确记录。',
        '', '首解间隔按至少 0.01 秒和至少 15% 的保守数值条件检查，每个最终案例重复 5 次。所有路径、规则输出、时间递推和 K 显示检查均来自实际数据线程；不同管线的计时没有拼接使用。',
        '', '未通过时不替换旧部署，也不把实验候选报成完整交付。实际桌面窗口与人工录制仍需单独验收。','',
        '记录：maps.json、screen_150000_150000.json、focused_screen.json、acceptance.json；每个试训目录保存 prepared_config、checkpoints、exports、episodes、训练日志、GUI 完整轨迹和 training_audit。']
    (RUN/'README.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
