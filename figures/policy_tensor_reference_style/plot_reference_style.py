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
from scipy.ndimage import map_coordinates, gaussian_filter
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
    rng = np.random.RandomState(SEED+41)
    fields = {}
    for kind in ['K', 'B']:
        fields[kind] = {
            'coarse': rng.normal(0, 1, (7, 8, 6)),
            'fine': gaussian_filter(rng.normal(0, 1, (13, 12, 14)), .55),
            'knots': [np.r_[0, np.sort(rng.uniform(.08, .92, n-2)), 1]
                      for n in [7, 8, 6]],
        }
    return fields


def response(kind, field, x):
    """Synthetic multiscale field, with uneven knot spacing and warped coordinates."""
    p = np.asarray(x)
    q = p.copy()
    q[..., 0] += .040*np.sin(7*p[..., 1]+3*p[..., 2])
    q[..., 1] += .035*np.sin(8*p[..., 2]-4*p[..., 0])
    q[..., 2] += .045*np.sin(6*p[..., 0]+5*p[..., 1])
    coords = np.stack([np.interp(q[..., i], field['knots'][i], np.arange(n))
                       for i, n in enumerate(field['coarse'].shape)])
    shape = q.shape[:-1]
    value = map_coordinates(field['coarse'], coords.reshape(3, -1), order=1, mode='nearest').reshape(shape)
    finecoords = np.moveaxis(np.clip(q, 0, 1), -1, 0).reshape(3, -1)*(np.array(field['fine'].shape)-1)[:, None]
    fine = map_coordinates(field['fine'], finecoords, order=1, mode='nearest').reshape(shape)
    value += .78*fine + (.12 if kind=='B' else -.025)
    unit = .5+.5*np.tanh((3.2 if kind=='K' else 1.9)*value)
    low, high = RANGES[kind]
    return low+(high-low)*unit


def panel(fig, pos, bar_pos, kind, field):
    ax = fig.add_axes(pos, projection='3d')
    ax.view_init(elev=25, azim=-57)
    ax.dist = 9.5
    edges = np.linspace(0, 1, 89)
    centers = (edges[:-1]+edges[1:])/2
    u, v = np.meshgrid(edges, edges, indexing='ij')
    a, b = np.meshgrid(centers, centers, indexing='ij')
    cmap = cm.get_cmap('plasma')
    norm = colors.Normalize(*RANGES[kind])
    # Back faces support the barely translucent front shell with saturated color.
    faces = [
        ((u, np.ones_like(u), v), (a, np.ones_like(a), b), [0, -1, 0], .96),
        ((np.zeros_like(u), u, v), (np.zeros_like(a), a, b), [1, 0, 0], .96),
        ((u, v, np.zeros_like(u)), (a, b, np.zeros_like(a)), [0, 0, 1], .96),
        ((u, np.zeros_like(u), v), (a, np.zeros_like(a), b), [0, 1, 0], .91),
        ((np.ones_like(u), u, v), (np.ones_like(a), a, b), [-1, 0, 0], .91),
        ((u, v, np.ones_like(u)), (a, b, np.ones_like(a)), [0, 0, -1], .91),
    ]
    for coordinates, locations, inward, opacity in faces:
        points = np.stack(locations, -1)
        rgb = cmap(norm(response(kind, field, points)))
        # A thin, weakly visible subsurface contribution, not an empty glass box.
        inner = sum(cmap(norm(response(kind, field, points+depth*np.array(inward))))
                    for depth in [.055, .13, .23])/3
        rgb[..., :3] = .90*rgb[..., :3]+.10*inner[..., :3]
        rgb[..., :3] *= .84 if inward == [-1, 0, 0] else (.97 if inward == [0, 1, 0] else 1.)
        rgb[..., 3] = opacity
        ax.plot_surface(*coordinates, rstride=1, cstride=1,
                        facecolors=rgb, shade=False,
                        linewidth=.13, edgecolor=(.10, .06, .15, .14), antialiased=True,
                        rasterized=True)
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
    save(fig, 'policy_tensor_reference_style', args.preview)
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
                        synthetic_coarse_K=fields['K']['coarse'], synthetic_coarse_B=fields['B']['coarse'])
    (OUT/'metadata.json').write_text(json.dumps({
        'data_type': 'synthetic_illustration', 'trained_model_used': False,
        'random_seed': SEED+41, 'grid_shape': [65, 65, 65],
        'input_order': ['G', 'branch_local_invalid_ratio', 'I'],
        'color_ranges': RANGES,
        'generator': 'uneven 7x8x6 controls, coordinate warp, multiscale texture, tanh contrast; surface opacity 0.91 and 10 percent subsurface color',
        'figure_label': 'Synthetic data — schematic visualization',
    }, indent=2)+'\n')
    print('Exported synthetic schematic figures (PNG/PDF/SVG) and reproducible data.')


if __name__ == '__main__':
    main()
