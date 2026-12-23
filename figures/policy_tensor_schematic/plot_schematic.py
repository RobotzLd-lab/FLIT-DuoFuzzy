#!/usr/bin/env python3
"""Illustrative synthetic fields only; these are not learned model outputs."""
import argparse
import json
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT/'paper_training/.deps'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 13, 'axes.labelsize': 14,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    'savefig.facecolor': 'white',
})
RANGES = {'K': (1., 6.), 'B': (20., 200.)}
SEED = 20261210


def build_fields():
    rng = np.random.RandomState(SEED)
    return {
        'K': rng.choice([-1., -.65, .65, 1.], size=(7, 7, 7), p=[.34, .16, .20, .30]),
        'B': rng.normal(.32, .78, size=(7, 7, 7)),
    }


def response(kind, coarse, x):
    """Smooth interpolation of a synthetic random 7^3 field with high contrast."""
    q = np.clip(np.asarray(x), 0., 1.)*6
    ix = np.minimum(q.astype(int), 5)
    t = q-ix
    t = t*t*(3-2*t)
    value = np.zeros(q.shape[:-1])
    for a in range(2):
        for b in range(2):
            for c in range(2):
                weight = ((t[..., 0] if a else 1-t[..., 0]) *
                          (t[..., 1] if b else 1-t[..., 1]) *
                          (t[..., 2] if c else 1-t[..., 2]))
                value += weight*coarse[ix[..., 0]+a, ix[..., 1]+b, ix[..., 2]+c]
    unit = .5+.5*np.tanh((3.5 if kind == 'K' else 1.9)*value)
    low, high = RANGES[kind]
    return low+(high-low)*unit


def panel(fig, pos, bar_pos, kind, field):
    ax = fig.add_axes(pos, projection='3d')
    ax.view_init(elev=25, azim=-57)
    ax.dist = 9.5
    edges = np.linspace(0, 1, 65)
    centers = (edges[:-1]+edges[1:])/2
    u, v = np.meshgrid(edges, edges, indexing='ij')
    a, b = np.meshgrid(centers, centers, indexing='ij')
    faces = [
        ((u, np.zeros_like(u), v), (a, np.zeros_like(a), b)),
        ((np.ones_like(u), u, v), (np.ones_like(a), a, b)),
        ((u, v, np.ones_like(u)), (a, b, np.ones_like(a))),
    ]
    cmap = cm.get_cmap('plasma')
    norm = colors.Normalize(*RANGES[kind])
    for coordinates, locations in faces:
        values = response(kind, field, np.stack(locations, -1))
        ax.plot_surface(*coordinates, rstride=1, cstride=1,
                        facecolors=cmap(norm(values)), shade=False,
                        linewidth=.10, edgecolor=(.08, .06, .12, .12), antialiased=True)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_zlim(0, 1)
    for name in ['x', 'y', 'z']:
        ticks = [1] if name == 'y' else [0, 1]
        getattr(ax, 'set_'+name+'ticks')(ticks)
        getattr(ax, 'set_'+name+'ticklabels')(['%.1f' % t for t in ticks])
        axis = getattr(ax, name+'axis')
        axis.set_pane_color((.97, .97, .97, 1))
        axis._axinfo['grid'].update(color=(.7, .7, .7, .5), linewidth=.55)
        axis.line.set_color('#999999')
    ax.tick_params(pad=0, labelsize=12)
    ax.set_xlabel('Global Invalid Ratio $G$', labelpad=5)
    ax.set_ylabel('Local Invalid Ratio $L^{%s}$' % kind, labelpad=5)
    ax.set_zlabel('Informed-set Measure $I$', labelpad=3)
    cax = fig.add_axes(bar_pos)
    scalar = cm.ScalarMappable(norm=norm, cmap=cmap)
    scalar.set_array([])
    cb = fig.colorbar(scalar, cax=cax)
    low, high = RANGES[kind]
    cb.set_ticks([low, (low+high)/2, high])
    cb.ax.tick_params(length=2, labelsize=12)
    cb.outline.set_linewidth(.6)
    cax.set_title(r'$\psi_K$' if kind == 'K' else r'$B$', fontsize=16, pad=9)


def save(fig, stem, preview):
    for ext in (['png'] if preview else ['png', 'pdf', 'svg']):
        fig.savefig(OUT/(stem+'.'+ext), dpi=220 if preview else 400)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    fields = build_fields()
    fig = plt.figure(figsize=(12.6, 6.35))
    for i, kind in enumerate(['K', 'B']):
        panel(fig, [.005+i*.5, .17, .425, .78], [.454+i*.5, .345, .012, .42], kind, fields[kind])
        fig.text(.235+i*.5, .09, r'(%s) Illustrative Tensor of $\mathcal{%s}$' % ('ab'[i], kind),
                 ha='center', va='center', fontsize=20)
    fig.text(.5, .025, 'Synthetic data — schematic visualization',
             ha='center', va='center', fontsize=11, color='#555555')
    save(fig, 'policy_tensor_schematic', args.preview)
    if args.preview:
        return
    for kind in ['K', 'B']:
        fig = plt.figure(figsize=(6.3, 6.35))
        panel(fig, [.01, .17, .85, .78], [.908, .345, .024, .42], kind, fields[kind])
        fig.text(.47, .09, r'Illustrative Tensor of $\mathcal{%s}$' % kind,
                 ha='center', va='center', fontsize=20)
        fig.text(.5, .025, 'Synthetic data — schematic visualization',
                 ha='center', va='center', fontsize=11, color='#555555')
        save(fig, kind+'_tensor_schematic', False)
    axis = np.linspace(0, 1, 65)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing='ij'), -1)
    values = {kind: response(kind, fields[kind], grid) for kind in ['K', 'B']}
    for kind, value in values.items():
        assert np.all(np.isfinite(value))
        assert RANGES[kind][0] <= value.min() <= value.max() <= RANGES[kind][1]
    np.savez_compressed(OUT/'synthetic_grid.npz', G=axis, L=axis, I=axis,
                        synthetic_psi_K=values['K'], synthetic_B=values['B'],
                        synthetic_coarse_K=fields['K'], synthetic_coarse_B=fields['B'])
    (OUT/'metadata.json').write_text(json.dumps({
        'data_type': 'synthetic_illustration', 'trained_model_used': False,
        'random_seed': SEED, 'grid_shape': [65, 65, 65],
        'input_order': ['G', 'branch_local_invalid_ratio', 'I'],
        'color_ranges': RANGES,
        'generator': '7^3 synthetic random control field, smoothstep trilinear interpolation, tanh contrast',
        'figure_label': 'Synthetic data — schematic visualization',
    }, indent=2)+'\n')
    print('Exported synthetic schematic figures (PNG/PDF/SVG) and reproducible data.')


if __name__ == '__main__':
    main()
