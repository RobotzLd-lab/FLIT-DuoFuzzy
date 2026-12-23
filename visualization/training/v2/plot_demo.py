"""Plot actual GUI-pipeline snapshots; no synthetic control values or GUI mocks."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

parser = argparse.ArgumentParser()
parser.add_argument('snapshots', type=Path)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--scene', default='2D')
args = parser.parse_args()
data = json.loads(args.snapshots.read_text())
rows = data['snapshot_rows']; x = np.array([r['iteration'] for r in rows])
fig, axes = plt.subplots(6, 1, figsize=(11, 14), sharex=True,
                         gridspec_kw={'height_ratios': [1, .8, 1, 1.3, 1.1, 1.1]})
b_events = [r for i, r in enumerate(rows) if r['B_calls'] and
            (i == 0 or r['B_calls'] != rows[i-1]['B_calls'])]
axes[0].step(x, [r['batch_size'] for r in rows], where='post', color='#55A6A0', label='Committed batch size')
axes[0].plot([r['iteration'] for r in b_events], [r['B'] for r in b_events],
             'o', color='#307E78', ms=4, label='Actual B decisions')
axes[0].set_ylabel('B'); axes[0].legend(loc='upper right', fontsize=8)
axes[1].step(x, [r['psi'] for r in rows], where='post', color='#D38727', lw=.9)
axes[1].set_ylabel('Learned psi K')
axes[2].step(x, [r['requested_K'] for r in rows], where='post', color='#D38727', lw=1, label='Requested K')
axes[2].step(x, [r['actual_neighbors'] for r in rows], where='post', color='#0B5DAE', lw=.8, alpha=.65, label='Returned neighbors')
axes[2].set_ylabel('Neighbors'); axes[2].legend(loc='upper right', fontsize=8)
for j, (label, color) in enumerate([('Global', '#505E72'), ('Local', '#CC4D4D'), ('Informed', '#79589A')]):
    observations = [r['K_observation'][j] if len(r['K_observation']) == 3 else np.nan for r in rows]
    axes[3].step(x, observations, where='post', color=color, lw=.9, label=label+' (K input)')
    if b_events:
        axes[3].scatter([r['iteration'] for r in b_events], [r['B_observation'][j] for r in b_events],
                        color=color, marker='^', s=20)
axes[3].set_ylabel('Actual ratios'); axes[3].legend(loc='upper right', fontsize=8)
for ax, key, label, color in [(axes[4], 'B_rule_weights', 'B rules', '#55A6A0'),
                             (axes[5], 'K_rule_weights', 'K rules', '#D38727')]:
    weights = np.array([r[key] if len(r[key]) == 27 else [0]*27 for r in rows]).T
    cmap = LinearSegmentedColormap.from_list(label, ['#FFFFFF', color])
    # Snapshots are event frames; a step plot explicitly preserves their frame coordinates.
    edges = np.r_[x, x[-1]+1]
    ax.pcolormesh(edges, np.arange(28), weights, cmap=cmap, vmin=0, vmax=1, shading='flat', rasterized=True)
    ax.set_ylim(27, 0); ax.set_yticks([.5, 13.5, 26.5]); ax.set_yticklabels(['1', '14', '27'])
    ax.set_ylabel(label)
for ax in axes:
    ax.axvline(data['first_solution_iteration']-1, ls='--', color='#888888', lw=.8)
    ax.grid(alpha=.15)
axes[-1].set_xlabel('Recorded visualization frame (dashed line: first valid solution)')
fig.suptitle('Actual '+args.scene+' controls and explicit fuzzy-rule activations\n'
             'No exploration noise; triangles mark the separate B-decision inputs', fontsize=12)
fig.tight_layout(rect=[0, 0, 1, .95])
args.output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(args.output, dpi=160)
fig.savefig(args.output.with_suffix('.svg'))
plt.close(fig)
print(args.output)

# Plot actual recorded geometry for inspection alongside the control traces.
# This is a static analysis artifact; the GUI and its drawing code are unchanged.
config_path=next((p/'config.json' for p in args.snapshots.parents if (p/'config.json').exists()),None)
if config_path:
    from matplotlib.patches import Rectangle, Circle, Ellipse
    from matplotlib.collections import LineCollection
    cfg=json.loads(config_path.read_text());scene=cfg['scene']
    picks=[]
    if b_events:
        for event in [b_events[0], b_events[len(b_events)//2], b_events[-1]]:
            picks.append(event)
    before=[r for r in rows if r['iteration']<data['first_solution_iteration']]
    picks.insert(1,before[-1] if before else rows[0])
    fig,maps=plt.subplots(2,2,figsize=(12,11))
    for ax,r in zip(maps.flat,picks[:4]):
        def box(center,width,color):
            ax.add_patch(Rectangle(np.asarray(center)-np.asarray(width)/2,*width,facecolor=color,edgecolor='none'))
        for obstacle in scene.get('fixedObstacles', []):
            box(obstacle['center'],obstacle['widths'],'#999999')
        for key,color in [('forward_tree','#249B52'),('reverse_tree','#348CF0')]:
            if r[key]:ax.add_collection(LineCollection(r[key],colors=color,linewidths=.7,alpha=.8))
        for key,color,size in [('new_samples','#20C997',9),('invalid_samples','#E04545',5)]:
            points=np.asarray(r[key])
            if len(points):ax.scatter(*points.T,c=color,s=size,zorder=4,alpha=.8)
        center=np.asarray(r['center']);neighbors=np.asarray(r['neighbors'])
        if len(center)==2 and len(neighbors):
            ax.add_collection(LineCollection([[center,n] for n in neighbors],colors='#E69B30',linewidths=.5,linestyles='dashed'))
            radius=float(np.linalg.norm(neighbors-center,axis=1).max())
            ax.add_patch(Circle(center,radius,fill=False,color='#E69B30',ls='--',lw=.9))
            ax.add_patch(Circle(center,r['observation_radius'],fill=False,color='#DF63B4',ls='--',lw=.9))
            ax.scatter(*center,c='#8B5A2B',s=28,zorder=5)
        start,goal=np.asarray(scene['start']),np.asarray(scene['goal'])
        ax.scatter(*start,c='#249B52',s=55,marker='*',zorder=6)
        ax.scatter(*goal,c='#7953A2',s=55,marker='*',zorder=6)
        if r['cost'] is not None:
            cost=r['cost'];distance=float(np.linalg.norm(goal-start))
            minor=np.sqrt(max(0,cost*cost-distance*distance))
            angle=float(np.degrees(np.arctan2(*(goal-start)[::-1])))
            ax.add_patch(Ellipse((start+goal)/2,cost,minor,angle=angle,fill=False,color='#888888',ls=':',lw=.8))
        branch=r['last_control'];obs=r[branch+'_observation'] if branch in ('B','K') else []
        label=' / '.join('%.3f'%v for v in obs)
        ax.set_title('Frame %d | B=%d | psi=%.2f | K=%d\n%s input G/L/I: %s'%(
            r['iteration'],r['batch_size'],r['psi'],r['requested_K'],branch,label),fontsize=10)
        ax.set(xlim=(-.5,.5),ylim=(-.5,.5),aspect='equal');ax.tick_params(labelsize=8)
    fig.suptitle(args.scene+' / actual recorded search geometry',fontsize=14)
    fig.tight_layout(rect=[0,0,1,.95]);fig.savefig(args.output.with_name('demo_geometry.png'),dpi=140);plt.close(fig)
