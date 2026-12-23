#!/usr/bin/env python3
"""True ellipsoidal volume rendering with synthetic, nonuniform interior fields."""
import argparse
import json
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT/'paper_training/.deps'))
import numpy as np
from scipy.ndimage import map_coordinates
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from PIL import Image

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix', 'font.size': 13,
                     'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'})
RANGES = {'K': (1., 6.), 'B': (20., 200.)}
CENTER = np.array([.5, .5, .5])
RADII = np.array([.44, .275, .46])
angle = np.deg2rad(16)
ROT = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
az, el = np.deg2rad(-57), np.deg2rad(23)
EYE = np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)])
RIGHT = np.array([-np.sin(az), np.cos(az), 0])
UP = np.cross(EYE, RIGHT)
EXTENT = [-.78, .78, -.73, .77]


def project(x):
    p = np.asarray(x)-CENTER
    return np.stack([p@RIGHT, p@UP], -1)


def make_volume(kind, n=97):
    rng = np.random.RandomState(7319 if kind == 'K' else 8137)
    axis = np.linspace(0, 1, n)
    xyz = np.stack(np.meshgrid(axis, axis, axis, indexing='ij'), -1)
    q = ((xyz-CENTER)@ROT)/RADII
    radius = np.linalg.norm(q, axis=-1)
    field = np.zeros(radius.shape)
    structure = np.zeros(radius.shape)
    specs = []
    # Unequal, rotated lobes distributed throughout the real ellipsoid volume.
    centers = [(-.40, -.24, .42), (.38, -.18, .33), (-.12, -.35, -.22),
               (.43, .26, -.30), (-.47, .30, -.20), (.10, .22, .57),
               (.05, -.10, -.63), (.55, .0, .05), (-.55, -.06, .05),
               (-.13, .40, .19), (.18, -.50, .05),
               (-.30, .02, .62), (.27, -.27, -.47), (-.38, -.27, -.43),
               (.05, .55, -.25), (.35, .40, .30)]
    for i, center in enumerate(centers):
        c = np.array(center)+rng.uniform(-.08, .08, 3)
        widths = rng.uniform(.10, .20, 3)
        widths[rng.randint(3)] *= rng.uniform(1.5, 2.1)
        matrix, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        local = (q-c)@matrix
        g = np.exp(-.5*np.sum((local/widths)**2, axis=-1))
        sign = -1 if i in ([2, 6, 8] if kind == 'K' else [0, 3, 7, 9]) else 1
        amp = rng.uniform(.8, 1.65)
        field += sign*amp*g
        structure = np.maximum(structure, rng.uniform(.85, 1.15)*g)
        specs.append({'center_normalized': c.tolist(), 'widths': widths.tolist(),
                      'rotation': matrix.tolist(), 'amplitude': float(sign*amp)})
    # Long-scale ripples make boundaries organic, without a Cartesian lattice.
    field += .16*np.sin(5*q[..., 0]+2*q[..., 2])*np.cos(3*q[..., 1]-q[..., 2])
    if kind == 'K':
        unit = .5+.5*np.tanh(2.6*(field-.35))
    else:
        unit = .5+.5*np.tanh(2.1*(field+.08))
    rgba = cm.get_cmap('plasma')(unit)
    # Depth shading follows the internal density gradient, with two-sided light.
    gradients = np.stack(np.gradient(structure, axis[1]-axis[0]), -1)
    magnitude = np.linalg.norm(gradients, axis=-1)
    light = np.array([-.4, -.6, .7]); light /= np.linalg.norm(light)
    diffuse = np.abs(gradients@light)/(magnitude+1e-8)
    shade = .77+.23*diffuse
    rgb = rgba[..., :3]*shade[..., None]
    # Translucent, well-defined internal lobes with a thin soft transition.
    density = .09+7.5/(1+np.exp(-(structure-.38)/.035))
    # Feather only the boundary; retain a visible translucent outer skin.
    fade = np.clip((1-radius)/.045, 0, 1)
    shell = .45*np.exp(-((radius-.975)/.020)**2)
    density = (density*fade+shell)*(radius<=1)
    return np.concatenate([rgb, density[..., None]], -1).astype(np.float32), specs


def raycast(volume, width, height, steps=160):
    sx = np.linspace(EXTENT[0], EXTENT[1], width)
    sy = np.linspace(EXTENT[3], EXTENT[2], height)
    xx, yy = np.meshgrid(sx, sy)
    origins = CENTER + xx[..., None]*RIGHT + yy[..., None]*UP + 2*EYE
    direction = -EYE
    local_o = ((origins-CENTER)@ROT)/RADII
    local_d = (direction@ROT)/RADII
    qa = np.dot(local_d, local_d)
    qb = 2*(local_o@local_d)
    qc = np.sum(local_o**2, axis=-1)-1
    discriminant = qb*qb-4*qa*qc
    valid = discriminant>0
    root = np.sqrt(discriminant[valid])
    near = (-qb[valid]-root)/(2*qa)
    far = (-qb[valid]+root)/(2*qa)
    delta = (far-near)/steps
    origin = origins[valid]
    transmittance = np.ones(len(near))
    accumulated = np.zeros((len(near), 3))
    grid_scale = volume.shape[0]-1
    for j in range(steps):
        distance = near+(j+.5)*delta
        p = origin+distance[:, None]*direction
        coords = (p*grid_scale).T
        density = map_coordinates(volume[..., 3], coords, order=1, prefilter=False, mode='constant')
        opacity = -np.expm1(-density*delta)
        weight = transmittance*opacity
        for channel in range(3):
            value = map_coordinates(volume[..., channel], coords, order=1, prefilter=False, mode='constant')
            accumulated[:, channel] += weight*value
        transmittance *= 1-opacity
    alpha = 1-transmittance
    out = np.zeros((height, width, 4))
    rgb = accumulated/np.maximum(alpha[:, None], 1e-12)
    out[valid] = np.concatenate([rgb, alpha[:, None]], -1)
    return out


def line3d(ax, a, b, color='#c7c7c7', lw=.6, alpha=.65, zorder=0):
    p = project([a, b])
    ax.plot(p[:, 0], p[:, 1], color=color, lw=lw, alpha=alpha, zorder=zorder)


def panel(fig, pos, barpos, kind, rgba):
    ax = fig.add_axes(pos)
    ax.set_xlim(EXTENT[:2]); ax.set_ylim(EXTENT[2:]); ax.set_aspect('equal'); ax.axis('off')
    # A sparse coordinate frame leaves the ellipsoidal outer shape unobstructed.
    for a, b in [([0, 0, 0], [0, 1, 0]), ([0, 1, 0], [1, 1, 0]),
                 ([0, 1, 0], [0, 1, 1]), ([0, 1, 1], [1, 1, 1])]:
        line3d(ax, a, b, alpha=.35)
    ax.imshow(rgba, extent=EXTENT, origin='upper', interpolation='bilinear', zorder=2)
    # Projected silhouette: the true tilted ellipsoid, not a cube or a texture.
    basis = np.stack([RIGHT, UP])
    covariance = basis@ROT@np.diag(RADII**2)@ROT.T@basis.T
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    theta = np.linspace(0, 2*np.pi, 300)
    outline = (eigenvectors@np.diag(np.sqrt(eigenvalues))@np.stack([np.cos(theta), np.sin(theta)])).T
    ax.plot(outline[:, 0], outline[:, 1], color='#5c5686', lw=.65, alpha=.36, zorder=3)
    # Sparse curved guides communicate the glass-like shell without a dense grid.
    t = np.linspace(0, 2*np.pi, 240)
    for latitude in [-.48, .35]:
        r = np.sqrt(1-latitude*latitude)
        local = np.stack([r*np.cos(t), r*np.sin(t), np.full_like(t, latitude)], -1)
        p = project(CENTER+(local*RADII)@ROT.T)
        ax.plot(p[:, 0], p[:, 1], color='#847b9c', lw=.45, alpha=.20, zorder=3)
    specs = [([0, 0, 0], [1, 0, 0], 'Global Invalid Ratio $G$', (0, -.075)),
             ([1, 0, 0], [1, 1, 0], 'Local Invalid Ratio $L^{%s}$' % kind, (.07, -.045)),
             ([1, 1, 0], [1, 1, 1], 'Informed-set Measure $I$', (.065, 0))]
    for index, (a, b, label, offset) in enumerate(specs):
        line3d(ax, a, b, color='#777777', lw=.75, alpha=1, zorder=4)
        ab = project([a, b]); middle = ab.mean(0)+offset
        angle = np.rad2deg(np.arctan2(*(ab[1]-ab[0])[::-1]))
        ax.text(*middle, label, ha='center', va='center', rotation=angle,
                rotation_mode='anchor', fontsize=12.5, zorder=4)
        for endpoint in ([0, 1] if index!=1 else [1]):
            p = ab[endpoint]
            tickoffset = np.array([-.018, -.035]) if index<2 else np.array([.026, 0])
            ax.text(*(p+tickoffset), '%.1f' % endpoint, fontsize=11,
                    ha='center', va='center', zorder=4)
    cax = fig.add_axes(barpos)
    low, high = RANGES[kind]
    scalar = cm.ScalarMappable(norm=colors.Normalize(low, high), cmap='plasma'); scalar.set_array([])
    cb = fig.colorbar(scalar, cax=cax); cb.set_ticks([low, (low+high)/2, high])
    cb.outline.set_linewidth(.6); cb.ax.tick_params(length=2, labelsize=11)
    cax.set_title(r'$\psi_K$' if kind=='K' else r'$B$', fontsize=16, pad=9)


def save(fig, name, preview):
    for suffix in (['png'] if preview else ['png', 'pdf', 'svg']):
        fig.savefig(OUT/(name+'.'+suffix), dpi=180 if preview else 400, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    images, fields = {}, {}
    for kind in ['K', 'B']:
        volume, fields[kind] = make_volume(kind)
        images[kind] = raycast(volume, 540 if args.preview else 1200, 520 if args.preview else 1154,
                               steps=112 if args.preview else 176)
        print('Rendered', kind, flush=True)
    fig = plt.figure(figsize=(12.6, 6.35))
    for i, kind in enumerate(['K', 'B']):
        panel(fig, [.01+i*.5, .13, .435, .80], [.46+i*.5, .34, .012, .40], kind, images[kind])
        fig.text(.235+i*.5, .085, r'(%s) Illustrative Response of $\mathcal{%s}$' % ('ab'[i], kind),
                 ha='center', va='center', fontsize=19)
    fig.text(.5, .027, 'Synthetic data — translucent ellipsoidal volume',
             ha='center', va='center', fontsize=11, color='#555555')
    save(fig, 'translucent_ellipsoid_schematic', args.preview)
    if args.preview:
        return
    for kind in ['K', 'B']:
        Image.fromarray(np.uint8(np.clip(images[kind], 0, 1)*255), 'RGBA').save(OUT/(kind+'_volume_transparent.png'))
        fig = plt.figure(figsize=(6.3, 6.35))
        panel(fig, [.02, .13, .87, .80], [.92, .34, .024, .40], kind, images[kind])
        fig.text(.47, .085, r'Illustrative Response of $\mathcal{%s}$' % kind,
                 ha='center', va='center', fontsize=19)
        fig.text(.5, .027, 'Synthetic data — translucent ellipsoidal volume',
                 ha='center', va='center', fontsize=10, color='#555555')
        save(fig, kind+'_translucent_ellipsoid', False)
    (OUT/'metadata.json').write_text(json.dumps({
        'data_type': 'synthetic_illustration', 'trained_model_used': False,
        'shape': 'tilted ellipsoid', 'center': CENTER.tolist(), 'semiaxes': RADII.tolist(),
        'rotation': ROT.tolist(), 'fields': fields, 'rendering': 'front-to-back volume ray casting; variable opacity',
        'PDF_SVG': 'vector text and axes with embedded high-resolution volume render',
        'figure_label': 'Synthetic data — translucent ellipsoidal volume',
    }, indent=2)+'\n')
    print('Export complete.', flush=True)


if __name__ == '__main__':
    main()
