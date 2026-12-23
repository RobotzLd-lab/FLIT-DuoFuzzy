#!/usr/bin/env python3
"""Synthetic ellipsoidal response illustration; no trained model is used."""
import argparse
import json
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent/'policy_tensor_schematic'))
import plot_schematic as layout
np, plt = layout.np, layout.plt
SEED = 20261211


def rotation(plane, degrees):
    a, b = {'xy': (0, 1), 'xz': (0, 2), 'yz': (1, 2)}[plane]
    angle = np.deg2rad(degrees)
    matrix = np.eye(3)
    matrix[a, a] = matrix[b, b] = np.cos(angle)
    matrix[a, b], matrix[b, a] = -np.sin(angle), np.sin(angle)
    return matrix


def make_fields():
    rng = np.random.RandomState(SEED)
    # Face-intersecting rotated ellipsoids; unequal lengths and irregular
    # placement replace the regular Cartesian patches of the previous sketch.
    specs = [
        ([.16, .025, .73], [.19, .10, .068], 'xz', 34),
        ([.64, .035, .83], [.23, .09, .064], 'xz', -28),
        ([.46, .025, .43], [.21, .10, .093], 'xz', 48),
        ([.81, .035, .19], [.17, .085, .065], 'xz', -19),
        ([.13, .035, .17], [.12, .085, .052], 'xz', 20),
        ([.97, .21, .60], [.09, .22, .077], 'yz', -31),
        ([.97, .68, .77], [.085, .22, .076], 'yz', 38),
        ([.96, .74, .23], [.095, .18, .087], 'yz', -16),
        ([.20, .26, .97], [.18, .078, .075], 'xy', 31),
        ([.63, .74, .97], [.24, .079, .080], 'xy', -26),
        ([.81, .28, .97], [.095, .17, .075], 'xy', 37),
        ([.43, .51, .96], [.13, .075, .09], 'xy', 68),
        ([.87, .08, .91], [.12, .09, .15], 'xz', -25),
    ]
    bumps = []
    for center, axes, plane, angle in specs:
        bumps.append({'center': (np.array(center)+rng.uniform(-.014, .014, 3)).tolist(),
                      'axes': (np.array(axes)*rng.uniform(.88, 1.12, 3)).tolist(),
                      'rotation': rotation(plane, angle+rng.uniform(-7, 7)).tolist(),
                      'amplitude': float(rng.uniform(1.9, 2.5))})
    holes = []
    # Independent, rounded low-value depressions on a warmer B background.
    for face in range(3):
        for _ in range(7):
            center = rng.uniform(.05, .95, 3)
            center[[1, 0, 2][face]] = [.025, .975, .975][face]
            axes = rng.uniform(.045, .095, 3)
            axes[rng.randint(3)] *= 1.8
            rot = rotation(['xy', 'yz', 'xz'][rng.randint(3)], rng.uniform(-80, 80))
            holes.append({'center': center.tolist(), 'axes': axes.tolist(),
                          'rotation': rot.tolist(), 'amplitude': float(rng.uniform(1.0, 1.8))})
    return {'K': bumps, 'B': holes}


def response(kind, ellipsoids, points):
    x = np.asarray(points, dtype=np.float64)
    if kind == 'K':
        field = -.95 + .10*np.sin(7*x[..., 0]+4*x[..., 1]-3*x[..., 2])
    else:
        field = .65 + .16*np.sin(8*x[..., 0]+3*x[..., 2]) + .10*np.cos(9*x[..., 1]-5*x[..., 2])
    for blob in ellipsoids:
        local = np.einsum('...j,jk->...k', x-np.asarray(blob['center']), np.asarray(blob['rotation']))
        radius = np.sum((local/np.asarray(blob['axes']))**2, axis=-1)
        contribution = blob['amplitude']*np.exp(-.5*radius)
        field += contribution if kind == 'K' else -contribution
    unit = .5+.5*np.tanh((2.7 if kind == 'K' else 1.35)*field)
    low, high = layout.RANGES[kind]
    return low+(high-low)*unit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    fields = make_fields()
    layout.response = response
    layout.OUT = OUT
    fig = plt.figure(figsize=(12.6, 6.35))
    for i, kind in enumerate(['K', 'B']):
        layout.panel(fig, [.005+i*.5, .17, .425, .78], [.454+i*.5, .345, .012, .42], kind, fields[kind])
        fig.text(.235+i*.5, .09, r'(%s) Illustrative Tensor of $\mathcal{%s}$' % ('ab'[i], kind),
                 ha='center', va='center', fontsize=20)
    fig.text(.5, .025, 'Synthetic data — schematic visualization', ha='center', va='center',
             fontsize=11, color='#555555')
    layout.save(fig, 'ellipsoidal_tensor_schematic', args.preview)
    if args.preview:
        return
    for kind in ['K', 'B']:
        fig = plt.figure(figsize=(6.3, 6.35))
        layout.panel(fig, [.01, .17, .85, .78], [.908, .345, .024, .42], kind, fields[kind])
        fig.text(.47, .09, r'Illustrative Tensor of $\mathcal{%s}$' % kind,
                 ha='center', va='center', fontsize=20)
        fig.text(.5, .025, 'Synthetic data — schematic visualization',
                 ha='center', va='center', fontsize=11, color='#555555')
        layout.save(fig, kind+'_ellipsoidal_schematic', False)
    axis = np.linspace(0, 1, 65)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing='ij'), -1)
    values = {kind: response(kind, fields[kind], grid) for kind in ['K', 'B']}
    for kind, value in values.items():
        assert np.all(np.isfinite(value))
        assert layout.RANGES[kind][0] <= value.min() <= value.max() <= layout.RANGES[kind][1]
    np.savez_compressed(OUT/'synthetic_ellipsoid_grid.npz', G=axis, L=axis, I=axis,
                        synthetic_psi_K=values['K'], synthetic_B=values['B'])
    (OUT/'metadata.json').write_text(json.dumps({
        'data_type': 'synthetic_illustration', 'trained_model_used': False,
        'seed': SEED, 'generator': 'rotated anisotropic Gaussian ellipsoids; K peaks and B depressions',
        'color_ranges': layout.RANGES, 'ellipsoids': fields,
        'figure_label': 'Synthetic data — schematic visualization',
    }, indent=2)+'\n')
    print('Exported ellipsoidal schematic figures and synthetic data.')


if __name__ == '__main__':
    main()
