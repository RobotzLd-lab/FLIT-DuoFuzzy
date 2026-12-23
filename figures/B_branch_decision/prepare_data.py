#!/usr/bin/env python3
"""Extract the paper model and a real post-solution event; reproduce B inference.

Standard library only. No planning, training, model or configuration changes.
"""
import csv
import itertools
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
RUN = ROOT / 'visualization/training/runs/pd2_firstcost_v3_g13_train2'
MODEL = ROOT / 'models/rules/flit_dec88a3e.model'
RECORD = RUN / 'development/ep000128/242000.json'
GUI = RUN / 'validation_ep000128/g13/default_FLITSTAR_RULES_V2_s241005_repeat0_w800ms/trace.json'
LABELS = ['low', 'mid', 'high']
AXES = ['G', 'L_B', 'I']


def read(path):
    return json.loads(path.read_text())


def source(path):
    return {'path': str(path)}


def write_json(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def write_csv(name, fields, rows):
    with (OUT / name).open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def infer(branch, observation, rule_order):
    """Float64 equivalent of core_v1/policy.h explicit ruleWeights/action.

    Returns (27 normalized weights, continuous B, executed integer B).
    Reject genuinely out-of-domain inputs, then clamp floating-point boundary
    overshoot up to 1e-12, exactly as the C++ explicit-rule reader does.
    """
    if len(observation) != 3:
        raise ValueError('Expected [G, L_B, I]')
    if any(not math.isfinite(x) or x < -1e-12 or x > 1+1e-12 for x in observation):
        raise ValueError('Fuzzy observation outside [0,1]')
    x = [min(1., max(0., float(v))) for v in observation]
    log_mu = [[-.5*((x[a]-branch['centers'][a][k])/branch['sigmas'][a][k])**2
               for k in range(3)] for a in range(3)]
    logits = [sum(log_mu[a][k] for a, k in enumerate(rule)) for rule in rule_order]
    maximum = max(logits)
    weights = [math.exp(value-maximum) for value in logits]
    denominator = sum(weights)
    weights = [value/denominator for value in weights]
    value = sum(w*z for w, z in zip(weights, branch['consequents']))
    return weights, value, math.floor(value+.5)


def grouped(weights, order):
    return [sum(w for w, rule in zip(weights, order) if rule[1] == j) for j in range(3)]


def main():
    model, metadata, cfg, result = read(MODEL), read(Path(str(MODEL)+'.json')), read(RUN/'config.json'), read(RECORD)
    branch, order = model['controllers']['B'], model['rule_order']
    assert order == [list(row) for row in itertools.product(range(3), repeat=3)]
    assert metadata['episode'] == 128
    assert model['format'] == 'flit_explicit_tsk_v2'

    assert result['valid']
    first = min(result['solutions'], key=lambda e: (e['time'], e['seq']))
    event = next(e for e in result['trace'] if e['kind'] == 'B'
                 and (e['time'], e['seq']) > (first['time'], first['seq']))
    # The immediately following batch confirms the request was actually executed.
    batch = next(b for b in result['batches'] if b['seq'] > event['seq'])
    obs = event['observation']
    weights, continuous, executed = infer(branch, obs, order)
    assert executed == event['action'] == batch['requested'] == batch['accepted']
    assert batch['committed']
    params = {
        'model_source': source(MODEL), 'metadata_source': source(Path(str(MODEL)+'.json')),
        'training_config_source': source(RUN/'config.json'),
        'episode': metadata['episode'], 'parameter_representation': 'physical_values_after_bounded_transforms',
        'input_order': AXES, 'input_domain': [[0., 1.]]*3,
        'input_preprocessing': 'No standardization or quantile remapping. Reject nonfinite/outside [-1e-12,1+1e-12], then clamp to [0,1].',
        'membership_label_order': LABELS, 'rule_index_formula_zero_based': 'r = 9*G_label + 3*L_B_label + I_label',
        'rule_order': order, 'B_round': 'floor(B_continuous + 0.5)',
        'B': branch, 'initial_calibration_B': cfg['actor']['calibration']['B'],
        'calibration_source': cfg['actor']['calibration_source'],
    }
    write_json('B_parameters.json', params)
    write_csv('B_memberships.csv', ['input', 'label', 'center', 'sigma', 'center_lower', 'center_upper'],
              [[axis, label, branch['centers'][a][k], branch['sigmas'][a][k], *branch['center_limits'][a][k]]
               for a, axis in enumerate(AXES) for k, label in enumerate(LABELS)])
    write_csv('B_consequents.csv', ['rule_index', 'G_label', 'L_B_label', 'I_label', 'consequent'],
              [[i, *[LABELS[k] for k in rule], branch['consequents'][i]] for i, rule in enumerate(order)])
    observation_record = {
        'run': str(RUN), 'record_source': source(RECORD), 'seed': result['seed'], 'episode': 128,
        'exploration_enabled': False,
        'exploration_evidence': 'source_snapshot/v2/train.py evaluate() passes False to runtime.episode(); ddpg_training/src/runtime.py forwards explore to Agent.action(). mode=train names the interactive execution interface.',
        'time_definition': 'Recorded effective planning seconds, excluding Python/IPC waiting; includes calibrated per-call inference charge.',
        'first_solution': first, 'decision': event, 'executed_batch': batch,
        'B_branch_decision_number_one_based': sum(e['kind'] == 'B' and e['seq'] <= event['seq'] for e in result['trace']),
        'inputs_as_passed_to_B': dict(zip(AXES, obs)),
        'B_continuous_recomputed': continuous, 'B_executed_recorded': executed,
        'normalized_rule_weights_recomputed': weights,
        'group_weights_recomputed': dict(zip(LABELS, grouped(weights, order))),
        'missing_observation_fields': [], 'new_planning_run_required': False,
    }
    write_json('post_solution_observation.json', observation_record)
    G, _, I = obs
    sweep, full = [], []
    for index in range(201):
        local = index/200.
        w, value, action = infer(branch, [G, local, I], order)
        groups = grouped(w, order)
        assert abs(sum(groups)-1) < 1e-12
        sweep.append([local, *groups, value, action])
        full.append([local, *w])
    write_csv('B_sweep_201.csv', ['L_B', 'weight_low', 'weight_mid', 'weight_high', 'B_continuous', 'B_executed'], sweep)
    write_csv('B_rule_weights_201.csv', ['L_B']+['w_%02d' % i for i in range(27)], full)

    # Independent stored C++ GUI rule weights and integer decisions, same model.
    gui_data = read(GUI)
    gui_config = read(GUI.parent/'config.json')
    gui_model = Path(gui_config['planner'][gui_data['planner']]['tensorFile'])
    assert json.loads(gui_model.read_text())['controllers'] == model['controllers']
    max_weight_error, decisions, old_calls = 0., [], 0
    for frame_index, frame in enumerate(gui_data['frames']):
        if frame['B_calls'] <= old_calls:
            continue
        old_calls = frame['B_calls']
        w, value, action = infer(branch, frame['B_observation'], order)
        error = max(abs(a-b) for a, b in zip(w, frame['B_rule_weights']))
        max_weight_error = max(max_weight_error, error)
        assert len(frame['B_rule_weights']) == 27 and error < 1e-12
        assert action == frame['B']
        decisions.append({'frame_index_zero_based': frame_index, 'iteration': frame['iteration'],
                          'frame_end_time': frame['time'], 'B_calls': frame['B_calls'],
                          'observation': frame['B_observation'], 'B_continuous': value, 'B_recorded': frame['B']})
    # Also validate every B decision in the selected no-noise development run.
    for e in result['trace']:
        if e['kind'] == 'B':
            assert infer(branch, e['observation'], order)[2] == e['action']
    validation = {'gui_source': source(GUI), 'gui_model_source': source(gui_model),
                  'checked_gui_B_decisions': len(decisions),
                  'maximum_weight_error_against_saved_cpp': max_weight_error,
                  'all_gui_integer_actions_match': True, 'gui_decisions': decisions,
                  'selected_development_actions_all_match': True,
                  'sweep_points': 201, 'L_B_domain': [0, 1], 'step': .005,
                  'max_group_sum_error': max(abs(sum(row[1:4])-1) for row in sweep),
                  'source_files': [source(p) for p in [MODEL, Path(str(MODEL)+'.json'), RECORD, RUN/'config.json']]}
    write_json('validation.json', validation)
    readme(params, observation_record, validation)
    print(json.dumps({'output': str(OUT), 'G': G, 'I': I, 'L_B_observed': obs[1],
                      'B_continuous': continuous, 'B_executed': executed,
                      'seq': event['seq'], 'time': event['time'],
                      'cpp_weight_error': max_weight_error}, indent=2))


def readme(params, record, validation):
    b, event = params['B'], record['decision']
    G, L, I = event['observation']
    rows = ['| 输入 | 标签 | 中心 m | 宽度 σ |', '|---|---|---:|---:|']
    for a, axis in enumerate(AXES):
        for j, label in enumerate(LABELS):
            rows.append('| %s | %s | %.17g | %.17g |' % (axis, label, b['centers'][a][j], b['sigmas'][a][j]))
    consequents = ['| r（从 0 开始） | G 标签 | L_B 标签 | I 标签 | 后件 z |', '|---:|---|---|---|---:|']
    for r, rule in enumerate(params['rule_order']):
        consequents.append('| %s | %s | %s | %s | %.17g |' % (r, *[LABELS[k] for k in rule], b['consequents'][r]))
    text = r'''# FLIT* B 分支决策机制：绘图数据

使用此前 `train_detail.md` 所依据的第 128 回合模型。全部参数来自现有训练导出，固定输入来自关闭探索噪声的真实规划记录，无需补采。

## 1. 文件与读取

- `B_sweep_201.csv`：主绘图数据，列为 `L_B,weight_low,weight_mid,weight_high,B_continuous,B_executed`。
- `B_parameters.json`：9 个中心、9 个宽度、27 个后件、排列顺序、标定参数和来源。
- `B_memberships.csv` / `B_consequents.csv`：便于直接读取的参数表。
- `post_solution_observation.json`：首解、选中决策及实际执行批次的原始记录摘录。
- `B_rule_weights_201.csv`：全部 27 条规则的权重，可复核三组汇总。
- `validation.json`：与已有 C++ 可视化记录的权重、执行动作交叉校验。
- `prepare_data.py`：仅使用 Python 标准库的完整提取、推理与扫点代码。

```python
import csv
import json
from pathlib import Path
p = Path(__file__).resolve().parent  # 改为数据目录亦可
parameters = json.loads((p / 'B_parameters.json').read_text())
with (p / 'B_sweep_201.csv').open() as f:
    rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
```

重建命令：

```bash
python3 /home/hu/ws_fuzzy/figures/B_branch_decision/prepare_data.py
```

## 2. 模型来源与排列

实际参数导出文件（内容是 JSON，扩展名为 `.model`）：

`MODEL_PATH`

旁边的 `flit_dec88a3e.model.json` 是元数据，不包含 45 个参数。

数组行依次为 `[G, L_B, I]`，各行列依次为 `[low, mid, high]`。`sigmas` 是高斯标准差 σ，不是方差。规则按 `(G_label,L_B_label,I_label)` 的字典序排列，标签编号 `low=0, mid=1, high=2`，I 标签变化最快：

\[
r=9i+3j+k,\qquad i,j,k\in\{0,1,2\}.
\]

## 3. 输入裁剪与标定

有效输入域为 `[0,1]^3`。使用记录中的 `observation` 直接推理，不对 G、L_B、I 做标准化、分位数映射或自由空间体积除法。I 对应规划器 `getInformedMeasure(solutionCost_)` 的观测值。

部署程序拒绝非有限数及超出 `[-1e-12,1+1e-12]` 的输入，再以 `clamp(x,0,1)` 消除边界浮点误差；不能将任意超范围测度默默压到 1。本次实际 I=1，无需修改。局部无效比例 L_B 为沿当前有效路径各离散状态的邻域无效比例的平均值；无邻域样本时回退到 G。首解前沿起点统计。

标定用于初始化并约束隶属函数参数，不改变输入数值。B 标定来自独立种子 `240010..240012`、两组常数探测动作 `(B,K)=(100,3),(180,5)`，共 16 个 B 观测。每轴通常取 5%、50%、95% 分位数；L_B 零值占比超过 20% 且存在正值时，以零及正值的 35%、90% 分位数初始化。中心裁剪到 `[0.001,0.999]`，最小间隔 0.025。相邻中点构成中心区间，外侧按间隔 0.65 倍延伸，内部边界各留 1e-4 间隔。初始宽度取相邻间隔的 0.55 倍（中间标签取较小间隔），裁剪至 `[0.008,0.30]`。

`B_parameters.json.initial_calibration_B` 保留全部原始标定锚点和区间；`B.center_limits` 是实际导出使用的 float32 边界，`B.width_limits=[0.005,0.45]`。导出中的 `centers/sigmas/consequents` 已是变换后的实际参数，可直接计算，不应再次做 sigmoid。

如从训练检查点恢复变换前参数，则使用：

\[
m=\ell+(u-\ell)\operatorname{sigmoid}(\alpha),\quad
\sigma=0.005+0.445\operatorname{sigmoid}(\beta),\quad
z=20+180\operatorname{sigmoid}(\nu).
\]

这里 α、β、ν 分别为 `raw_centers`、`raw_widths`、`raw_consequents`。训练按 float32 还原参数后导出；部署将这些导出值读为 float64 推理。复现最终模型优先读取导出文件，避免重新计算引入舍入差异。

## 4. 九组高斯参数

MEMBERSHIP_TABLE

## 5. 二十七条规则后件

CONSEQUENT_TABLE

## 6. 选中的真实首解后批次决策

运行文件：`RECORD_PATH`

- 开发运行种子：242000；检查点：ep000128。
- 首解事件：`seq=52`，`time=0.06799966843174998 s`，`cost=1.580145833546615`。
- 选中其后第一条 B 决策：`seq=53`，本次运行第 2 次 B 决策，`time=EVENT_TIME s`。
- 实际输入：`G=FIXED_G`，`L_B=OBSERVED_L`，`I=FIXED_I`。
- 原始统计：有效样本 140、无效样本 45，因此 `G=45/(140+45)`。
- 连续输出重算值：`B_continuous=CONTINUOUS`；记录中的动作：`B=152`。
- 随后 `seq=54` 的 `batch_id=2` 批次已提交，`requested=accepted=152`，证明这条请求实际执行。

该文件的 `mode="train"` 表示交互式运行接口，并不表示开启探索。训练源码快照 `source_snapshot/v2/train.py` 的 `evaluate()` 调用 `runtime.episode(..., False)`；运行时将其作为 `explore=False` 传给 `Agent.action()`。因此这条开发记录没有探索噪声。

时间为记录中的有效规划时间，排除 Python 策略计算及通信等待，计入按调用次数累计的标定推理开销。它不是 GUI 帧结束时间。

## 7. 扫点与汇总定义

固定 `G=FIXED_G`、`I=FIXED_I`，令 `L_B=n/200`，`n=0,...,200`，共 201 点，步长 0.005，包含两端点。实际观测 L_B 未强行替换成最近网格点，精确观测输出单独保存在 JSON 中。

\[
\log f_{ijk}=-\frac12\sum_{a=0}^2
\left(\frac{x_a-m_{a,k_a}}{\sigma_{a,k_a}}\right)^2,
\quad w_{ijk}=\operatorname{softmax}(\log f)_{ijk}.
\]

\[
W_j=\sum_{i=0}^2\sum_{k=0}^2 w_{ijk},\qquad
B_{\rm continuous}=\sum_{i,j,k}w_{ijk}z_{ijk},\qquad
B_{\rm executed}=\lfloor B_{\rm continuous}+0.5\rfloor.
\]

每组汇总 9 条规则，每行三组权重之和为 1。执行值采用 C++ 程序的向最近整数取整、半值向上规则；不能用 Python 的银行家舍入 `round()` 替代。

对这个完整的 3×3×3 乘积规则网格，G 与 I 的因子会在三组权重中约掉，所以 `W_j=μ_L,j/Σ_q μ_L,q`；连续输出仍由全部 27 条后件共同决定，并依赖固定的 G、I。主 CSV 按 27 条规则先计算，再汇总，没有用三条规则近似。

低、中、高是经标定得到的相对标签。此模型的 L_B 低标签高斯更宽，在较大的 L_B 尾部可能重新占优；CSV 保留实际响应，不人为修成单调切换。图中可另加局部放大区间展示中心附近的变化，完整扫点域仍为 `[0,1]`。

## 8. 验证与实现依据

使用同一模型的已有 C++ GUI 记录交叉校验了 GUI_COUNT 次不同 B 决策：27 条归一化权重最大绝对误差为 GUI_ERROR，全部整数动作一致；选中开发运行的所有 B 动作也完全一致。201 行汇总权重与 1 的最大偏差为 SUM_ERROR。

实现依据：

- `visualization/training/runs/pd2_firstcost_v3_g13_train2/source_snapshot/v2/rules.py`：标定、实际参数变换、规则排列。
- 同目录 `train.py`：模型导出、确定性开发评估和动作取整。
- `ompl/pdt/src/factories/learned_flit/core_v1/policy.h`：实际部署的输入检查、27 规则权重及 `floor(value+0.5)`。
- `ompl/pdt/src/factories/learned_flit/core_v1/overlay/ompl/geometric/planners/informedtrees/flitstar/src/RandomGeometricGraph.cpp`：`paperObservation()` 的 G、L_B、I 定义。

已有记录完整包含所需首解后观测、事件次序、执行动作和批次结果，本次不需要新增规划运行。
'''
    replacements = {
        'MODEL_PATH': str(MODEL),
        'MEMBERSHIP_TABLE': '\n'.join(rows), 'CONSEQUENT_TABLE': '\n'.join(consequents),
        'RECORD_PATH': str(RECORD), 'EVENT_TIME': repr(event['time']),
        'FIXED_G': repr(G), 'FIXED_I': repr(I), 'OBSERVED_L': repr(L),
        'CONTINUOUS': repr(record['B_continuous_recomputed']),
        'GUI_COUNT': str(validation['checked_gui_B_decisions']),
        'GUI_ERROR': str(validation['maximum_weight_error_against_saved_cpp']),
        'SUM_ERROR': str(validation['max_group_sum_error']),
    }
    for key, value in replacements.items():
        text = text.replace(key, value)
    (OUT/'README.md').write_text(text)


if __name__ == '__main__':
    main()
