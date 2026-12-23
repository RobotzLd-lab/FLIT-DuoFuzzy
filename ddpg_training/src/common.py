"""Experiment identity, isolated random streams and atomic artifacts."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import random
import secrets
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'ddpg_training'
CONFIG = BASE / 'configs/pa8_fuzzy_ddpg_v2.json'
BUILD = BASE / 'build'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def read(path):
    data = json.loads(Path(path).read_text())
    if isinstance(data, dict) and isinstance(data.get('scene'), dict):
        extra = os.environ.get('FLIT_SCENE_FILE')
        if extra:
            supplied = json.loads(Path(extra).read_text(encoding='utf-8'))
            details = supplied.get('scene', supplied)
            if any(k in details and details[k] != v for k,v in data['scene'].items()):
                raise ValueError('External context conflicts with the selected preset')
            data['scene'].update(details)
    return data


def write(path, value, replace=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        raise FileExistsError(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def config(path=None):
    cfg = read(path or CONFIG)
    if 'start' in cfg['scene'] and not {'name','type','goal','maxTime','free_volume'} <= cfg['scene'].keys():
        raise ValueError('Provide a complete planning context via FLIT_SCENE_FILE before training')
    profile_b = cfg['version'] in ('pb4_fuzzy_ddpg_v1','pb8_fuzzy_ddpg_v1','pb16_fuzzy_ddpg_v1')
    pa4 = cfg['version'] == 'pa4_fuzzy_ddpg_v1'
    pa16 = cfg['version'] == 'pa16_fuzzy_ddpg_v1'
    pc4 = cfg['version'] in ('pc4_fuzzy_ddpg_v1','pc4_fuzzy_ddpg_v2')
    pc8 = cfg['version'] == 'pc8_fuzzy_ddpg_v1'
    pc16 = cfg['version'] == 'pc16_fuzzy_ddpg_v1'
    pd4v2 = cfg['version'] == 'pd4_fuzzy_ddpg_v2'
    pd8 = cfg['version'] == 'pd8_fuzzy_ddpg_v1'
    pd16 = cfg['version'] == 'pd16_fuzzy_ddpg_v1'
    optimized_profile_d = pd4v2 or pd8 or pd16
    pd4 = cfg['version'] in ('pd4_fuzzy_ddpg_v1','pd4_fuzzy_ddpg_v2')
    continuation = cfg['version'] in ('pc4_fuzzy_ddpg_v2','pa8_fuzzy_ddpg_v3_6','pa8_fuzzy_ddpg_v3_7','pa8_fuzzy_ddpg_v3_8','pa8_fuzzy_ddpg_v3_9')
    expected_reward='benchmark_trajectory_v4_first_solution' if profile_b or cfg['version'] in ('pd16_fuzzy_ddpg_v1','pd8_fuzzy_ddpg_v1','pd4_fuzzy_ddpg_v2','pd4_fuzzy_ddpg_v1','pc16_fuzzy_ddpg_v1','pc8_fuzzy_ddpg_v1','pc4_fuzzy_ddpg_v2','pa8_fuzzy_ddpg_v3_8','pa8_fuzzy_ddpg_v3_9') else 'benchmark_trajectory_v3'
    if ((not profile_b and cfg['version'] not in ('pd16_fuzzy_ddpg_v1','pd8_fuzzy_ddpg_v1','pd4_fuzzy_ddpg_v2','pd4_fuzzy_ddpg_v1','pc16_fuzzy_ddpg_v1','pc8_fuzzy_ddpg_v1','pc4_fuzzy_ddpg_v2','pc4_fuzzy_ddpg_v1','pa16_fuzzy_ddpg_v1','pa4_fuzzy_ddpg_v1','pa8_fuzzy_ddpg_v3_5','pa8_fuzzy_ddpg_v3_6','pa8_fuzzy_ddpg_v3_7','pa8_fuzzy_ddpg_v3_8','pa8_fuzzy_ddpg_v3_9')) or cfg['reward']['version'] != expected_reward
            or cfg['algorithm'] != 'DDPG' or cfg['independent_controllers'] != ['B', 'K']
            or (not continuation and (not cfg['fresh_initialization'] or cfg['inherit_weights_or_replay']))
            or (continuation and (cfg['fresh_initialization'] or not cfg['inherit_weights_or_replay']))):
        raise ValueError('Unsupported or changed training specification')
    if cfg['scene']['maxTime'] != cfg['reward']['budget_seconds']:
        raise ValueError('Inconsistent horizon')
    expected_network={'conv_kernel_sizes':[3,5,7],'conv_channels_each':16,'conv_padding':'same',
        'branch_fusion':'elementwise_mean_after_relu','hidden_sizes':[64,128,128,64,32],
        'hidden_activation':'ReLU','actor_weights':'softmax','tsk_B':[20,110,200],'tsk_K':[3,9,15],
        'critic_action_fusion':'concat_normalized_action_after_state_encoder',
        'critic_hidden_activation':'LeakyReLU','critic_negative_slope':.01}
    if profile_b or cfg['version'] in ('pa8_fuzzy_ddpg_v3_9','pc4_fuzzy_ddpg_v2','pc8_fuzzy_ddpg_v1','pc16_fuzzy_ddpg_v1','pd4_fuzzy_ddpg_v1','pd4_fuzzy_ddpg_v2','pd8_fuzzy_ddpg_v1','pd16_fuzzy_ddpg_v1'):
        expected_network['critic_action_fusion']='concat_normalized_action_and_training_context_after_state_encoder'
        if cfg['learning'].get('critic_context')!=['remaining_fraction','log_q_fraction']:
            raise ValueError('Unimplemented training Critic context')
    if profile_b or optimized_profile_d or cfg['version']=='pa8_fuzzy_ddpg_v3_7' or (cfg['version'] in ('pa8_fuzzy_ddpg_v3_8','pa8_fuzzy_ddpg_v3_9') and
            cfg['deployment'].get('inference_contract')=='fuzzy_ddpg_v2'):
        expected_network['tsk_K']=[1,8,15]
        if cfg['deployment'].get('inference_contract')!='fuzzy_ddpg_v2':
            raise ValueError('Expanded actions require versioned v2 inference contract')
    if any(cfg['network'].get(k)!=v for k,v in expected_network.items()):
        raise ValueError('Network specification is not implemented by this runtime')
    if (cfg['features']['version']!=('flit_observation_v1' if pa4 or pa16 or pc4 or pc8 or pc16 or pd4 or pd8 or pd16 or profile_b else 'pa8_observation_v1') or cfg['features']['q_log_floor']!=2 or
            cfg['planner']['rgg_eta']!=1.001 or ('free_volume' in cfg['scene'] and not 0 < cfg['scene']['free_volume'] <= 1) or
            cfg['deployment']['bins_each_axis']!=201 or cfg['deployment']['dtype']!='float32' or
            cfg['deployment']['interpolation']!='trilinear' or cfg['learning']['actor_critic_update_ratio'] not in ('1:1','critic_warmup_then_1:1') or
            cfg['learning']['B_updates_per_new_transition']!=1 or cfg['learning']['warmup_episodes']!=128 or
            cfg['learning']['critic_weight_decay']!=0 or
            cfg['planner'].get('full_collision_check_order')!='midpoint63_then_remaining_full_grid'):
        raise ValueError('Configuration changes require an explicit runtime adaptation and new preflight')
    if optimized_profile_d:
        if cfg['deployment'].get('inference_contract') != 'fuzzy_ddpg_v2':
            raise ValueError('Expanded policy requires its explicit expanded-action interface')
        if cfg['learning'].get('reward_potential') != 'discounted_ideal_solved_time_v1':
            raise ValueError('Expanded policy requires its registered training reward potential')
        exploration = cfg['exploration']
        if exploration.get('warmup') != 'balanced_episode_constant_grid':
            raise ValueError('Expanded policy requires balanced episode exploration')
        actions = exploration['warmup_episode_actions']
        expected_pairs = [(b,k) for b in (20,50,110,200) for k in (1,3,8,15)]*8
        if sorted(zip(actions['B'],actions['K'])) != sorted(expected_pairs) or len(actions['B'])!=128 or len(actions['K'])!=128:
            raise ValueError('Expanded policy warmup must cover each B/K pair exactly eight times')
        if cfg['features']['gaussian_centers'] != [[0,.02,.05],[0,.05,.15],[0,.5,1]] or cfg['features']['gaussian_sigma'] != [[.02],[.06],[.25]]:
            raise ValueError('Expanded policy per-feature fuzzification differs from its specification')
    scene = cfg['scene']
    if 'start' in scene:
        import math
        cfg['reward'].setdefault('distance_lower_bound', math.dist(scene['start'], scene['goal']))
    elif set(scene) - {'dimensions','maxTime','boundarySideLengths','goalType','collisionCheckResolution','objective'}:
        raise ValueError('Partial external planning context')
    if 'start' in scene and not all(len(scene[key]) == scene['dimensions'] for key in ('start','goal','boundarySideLengths')):
        raise ValueError('Inconsistent planning dimensions')
    return cfg


def context_fields(scene_type):
    """Select native context keys from the supplied experiment file."""
    common=('type','goalType','dimensions','start','goal','boundarySideLengths',
            'maxTime','collisionCheckResolution')
    extra = os.environ.get('FLIT_SCENE_FILE')
    if not extra:
        return common
    supplied = json.loads(Path(extra).read_text(encoding='utf-8'))
    fields = supplied.get('scene', supplied).get('context_fields', [])
    return tuple(dict.fromkeys((*common, *fields)))


def environment():
    env = dict(os.environ)
    env.pop('LD_PRELOAD', None)
    env.pop('PAPER_FLIT_PROFILE', None)
    env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    cache=BUILD/'texcache'; cache.mkdir(parents=True,exist_ok=True)
    env.update(TEXMFCACHE=str(cache),TEXMFVAR=str(cache))
    env['LD_LIBRARY_PATH'] = '/opt/ros/noetic/lib:/opt/ros/noetic/lib/x86_64-linux-gnu:' + str(ROOT/'install/ompl/lib')
    return env


def identity():
    files = [CONFIG, BASE/'CMakeLists.txt', BASE/'run.sh', BASE/'__main__.py',
             ROOT/'paper_training/agent.py', ROOT/'paper_training/prepare.py',
             ROOT/'paper_training/cpp/observation.inc', ROOT/'paper_training/benchmark_deployment/run_benchmark.sh',
             ROOT/'install/ompl/lib/libompl.so.1.5.2']
    for folder, pattern in [('src','*.py'),('cpp','*'),('scripts','*.py'),('tests','*.py')]:
        files += sorted((BASE/folder).glob(pattern))
    files += [BUILD/'paper_training_worker', BUILD/'paper_benchmark', BUILD/'benchmark_report', BUILD/'paper_queue_check']
    files += sorted((BUILD/'generated/overlay').rglob('*.h'))
    files += sorted((BUILD/'generated/overlay').rglob('*.cpp'))
    files += [BUILD/'generated/paper_benchmark.cpp', BUILD/'generated/pdt_base_report.cpp', BUILD/'generated/overlay/upstream_hashes.json']
    files += sorted((BASE/'configs').glob('*.json'))
    files += [ROOT/'ompl/pdt/build-fuzzy/bin/benchmark', ROOT/'ompl/pdt/src/factories/src/learned_flit.cpp']
    files += sorted(p for p in (ROOT/'ompl/pdt/src/factories/learned_flit/core_v1').rglob('*') if p.is_file())
    return {str(p.relative_to(ROOT)): sha(p) for p in files if p.is_file()}


def panels(cfg, master=None):
    master = secrets.randbits(64) if master is None else master
    rng = random.Random(master)
    used = set()
    def draw(n):
        out = []
        while len(out) < n:
            s = rng.randrange(1, 2**32)
            if s not in used:
                used.add(s); out.append(s)
        return out
    streams = dict(zip(('init_B','init_K','explore_B','explore_K','replay_B','replay_K',
                        'monitor_B','monitor_K','evaluation_order'), draw(9)))
    return {'master': master, 'streams': streams,
            'training': draw(cfg['experiment']['training_episodes_max']),
            'development': draw(cfg['experiment']['development_seeds']),
            'test': draw(cfg['experiment']['independent_test_seeds']),
            'display': [draw(100) for _ in range(cfg['benchmark_target']['report_acceptance']['default_max_random_reports'])]}


@contextlib.contextmanager
def timing_lock():
    import fcntl
    path = ROOT/'ompl/pdt/build-fuzzy/.flit_benchmark.lock'
    with path.open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another training/benchmark process holds the shared timing lock')
        yield


def run_json(command, data=None, timeout=120):
    result = subprocess.run([str(v) for v in command], input=None if data is None else json.dumps(data, allow_nan=False),
                            text=True, capture_output=True, env=environment(), cwd=ROOT, timeout=timeout)
    if result.returncode:
        raise RuntimeError('Native command failed:\n' + result.stderr[-4000:] + result.stdout[-4000:])
    return json.loads(result.stdout)
