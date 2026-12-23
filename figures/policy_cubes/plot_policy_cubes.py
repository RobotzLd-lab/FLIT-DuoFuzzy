#!/usr/bin/env python3
"""Render PB2 ep000128's exact TSK policy on a three-dimensional input cube."""
import hashlib
import json
import math
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / 'paper_training/.deps'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401; register projection on older matplotlib

MODEL = ROOT / 'models/rules/flit_fe14ef6e.model'
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 13, 'axes.labelsize': 14,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    'savefig.facecolor': 'white',
})


def evaluate(branch, observations, order):
    """Stable 27-rule inference, using exported physical parameters in float64."""
    x = np.asarray(observations, dtype=np.float64)
    assert x.shape[-1] == 3 and np.all(np.isfinite(x))
    assert np.all(x >= 0) and np.all(x <= 1)
    logmu = -.5*((x[..., :, None]-np.asarray(branch['centers']))/np.asarray(branch['sigmas']))**2
    idx = np.asarray(order)
    logits = sum(logmu[..., a, idx[:, a]] for a in range(3))
    weights = np.exp(logits-np.max(logits, axis=-1, keepdims=True))
    weights /= np.sum(weights, axis=-1, keepdims=True)
    return np.sum(weights*np.asarray(branch['consequents']), axis=-1)


def full_grid(branch, axis, order):
    result = np.empty((len(axis),)*3, dtype=np.float64)
    local, measure = np.meshgrid(axis, axis, indexing='ij')
    for i, global_ratio in enumerate(axis):
        result[i] = evaluate(branch, np.stack([np.full_like(local, global_ratio), local, measure], -1), order)
    return result


def draw_cube(fig, rect, colorbar_rect, kind, branch, order, scale):
    ax = fig.add_axes(rect, projection='3d')
    ax.view_init(elev=24, azim=-57)
    # Matplotlib 3.1 has no set_box_aspect. Equal data limits and this short
    # camera distance reproduce the compact perspective of the reference.
    ax.dist = 9.5
    edge = np.linspace(0, 1, 101)
    mid = (edge[:-1]+edge[1:])/2
    u, v = np.meshgrid(edge, edge, indexing='ij')
    uc, vc = np.meshgrid(mid, mid, indexing='ij')
    cmap = cm.get_cmap('plasma')
    norm = colors.Normalize(*scale)
    # Three visible exterior faces. All surface cells use exact policy values
    # at cell centers, with the fixed face coordinate exactly 0 or 1.
    faces = [
        ((u, np.zeros_like(u), v), (uc, np.zeros_like(uc), vc)),
        ((np.ones_like(u), u, v), (np.ones_like(uc), uc, vc)),
        ((u, v, np.ones_like(u)), (uc, vc, np.ones_like(uc))),
    ]
    for coordinates, centers in faces:
        value = evaluate(branch, np.stack(centers, -1), order)
        ax.plot_surface(*coordinates, facecolors=cmap(norm(value)),
                        rstride=1, cstride=1, shade=False, antialiased=False,
                        linewidth=0, edgecolor='none')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_zlim(0, 1)
    for name in ['x', 'y', 'z']:
        getattr(ax, 'set_'+name+'ticks')([0, 1])
        getattr(ax, 'set_'+name+'ticklabels')(['0.0', '1.0'])
        axis = getattr(ax, name+'axis')
        axis.set_pane_color((.97, .97, .97, 1))
        axis._axinfo['grid'].update(color=(.72, .72, .72, .5), linewidth=.55)
        axis.line.set_color('#999999')
    ax.tick_params(pad=0, labelsize=12)
    ax.set_xlabel('Global Invalid Ratio $G$', labelpad=5)
    ax.set_ylabel('Local Invalid Ratio $L^{%s}$' % kind, labelpad=5)
    ax.set_zlabel('Informed-set Measure $I$', labelpad=3)
    cax = fig.add_axes(colorbar_rect)
    scalar = cm.ScalarMappable(norm=norm, cmap=cmap)
    scalar.set_array([])
    cb = fig.colorbar(scalar, cax=cax)
    cb.set_ticks([scale[0], (scale[0]+scale[1])/2, scale[1]])
    cb.ax.tick_params(length=2, labelsize=12)
    cb.outline.set_linewidth(.6)
    cax.set_title(r'$\psi_K$' if kind == 'K' else r'$B$', fontsize=16, pad=9)
    return ax


def save(fig, stem):
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(OUT/(stem+'.'+ext), dpi=400)
    plt.close(fig)


def main():
    model = json.loads(MODEL.read_text())
    meta = json.loads(Path(str(MODEL)+'.json').read_text())
    digest = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    assert model['format'] == 'flit_explicit_tsk_v2' and meta['episode'] == 128
    order = model['rule_order']
    axis = np.linspace(0, 1, 101)
    cubes = {k: full_grid(model['controllers'][k], axis, order) for k in ['K', 'B']}
    scales = {k: (math.floor(cubes[k].min()), math.ceil(cubes[k].max())) for k in cubes}
    # Independent Cartesian-factorization check of the full 27-rule calculation.
    errors = {}
    for kind in cubes:
        branch = model['controllers'][kind]
        memberships = []
        for a in range(3):
            logits = -.5*((axis[:, None]-np.asarray(branch['centers'][a]))/np.asarray(branch['sigmas'][a]))**2
            mu = np.exp(logits-logits.max(axis=1, keepdims=True))
            memberships.append(mu/mu.sum(axis=1, keepdims=True))
        reference = np.einsum('ai,bj,ck,ijk->abc', *memberships, np.asarray(branch['consequents']).reshape(3, 3, 3), optimize=True)
        errors[kind] = float(np.max(np.abs(reference-cubes[kind])))
        assert errors[kind] < 1e-9
        assert cubes[kind].min() >= branch['bounds'][0] and cubes[kind].max() <= branch['bounds'][1]
    np.savez_compressed(OUT/'policy_grid.npz', G=axis, L=axis, I=axis,
                        psi_K=cubes['K'], B_continuous=cubes['B'],
                        B_executed=np.floor(cubes['B']+.5).astype(np.int16))
    report = {
        'model': str(MODEL), 'episode': 128,
        'input_axis_order': ['G', 'branch_local_invalid_ratio', 'I'],
        'grid_shape': [101, 101, 101], 'domain': [0, 1],
        'surface_faces': ['L=0', 'G=1', 'I=1'], 'surface_color': 'exact policy output at each surface cell center',
        'B_color': 'continuous output before floor(B+0.5)',
        'K_color': 'continuous multiplier psi_K; not the executed neighbor count',
        'data_range': {k: [float(cubes[k].min()), float(cubes[k].max())] for k in cubes},
        'colorbar_limits': scales, 'full_grid_factorization_max_error': errors,
    }
    (OUT/'metadata.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)
    fig = plt.figure(figsize=(12.6, 6.1))
    for i, kind in enumerate(['K', 'B']):
        draw_cube(fig, [.005+i*.5, .145, .425, .80], [.454+i*.5, .32, .012, .43],
                  kind, model['controllers'][kind], order, scales[kind])
        fig.text(.235+i*.5, .065, r'(%s) Trained Policy of $\mathcal{%s}$' % ('ab'[i], kind),
                 ha='center', va='center', fontsize=20)
    save(fig, 'policy_cubes')
    for kind in ['K', 'B']:
        fig = plt.figure(figsize=(6.3, 6.1))
        draw_cube(fig, [.01, .145, .85, .80], [.908, .32, .024, .43],
                  kind, model['controllers'][kind], order, scales[kind])
        fig.text(.47, .065, r'Trained Policy of $\mathcal{%s}$' % kind,
                 ha='center', va='center', fontsize=20)
        save(fig, kind+'_policy_cube')
    assert hashlib.sha256(MODEL.read_bytes()).hexdigest() == digest
    print('Saved combined and individual figures as PNG/PDF/SVG, plus the full numerical grid.', flush=True)


if __name__ == '__main__':
    main()
