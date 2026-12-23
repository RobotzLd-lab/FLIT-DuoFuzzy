"""Static scientific figures from saved geometry and actual measured traces."""
import argparse
import math
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0,str(Path(__file__).parent))
from map_search import BASE,RUN,read


def map_plot(run):
    case=read(run/'map_selection.json')['candidate'];scene=case['scene']
    fig,ax=plt.subplots(figsize=(8,8))
    for i,r in enumerate(scene['fixedObstacles']):
        x,y=r['center'];w,h=r['widths']
        ax.add_patch(Rectangle((x-w/2,y-h/2),w,h,facecolor='#414858' if i<2*case['walls'] else '#a6adb8',edgecolor='#59616d',linewidth=.5))
    for data,color,label,style in [(case['reference_valid_clearance'],'#079455','Shortest reference','-'),
        (case['wide_route_reference'],'#dc7900','Alternative route','--')]:
        x,y=zip(*data['path']);ax.plot(x,y,style,color=color,lw=2.5,label=label+' (%.4f)'%data['cost'])
    bottom=[scene['start'],[-.16,-.45],[.38,-.45],scene['goal']]
    cost=sum(math.dist(a,b) for a,b in zip(bottom,bottom[1:]))
    x,y=zip(*bottom);ax.plot(x,y,':',color='#7547b2',lw=2,label='Reserved lower route (%.4f)'%cost)
    for point,color,label in [(scene['start'],'#146ad5','S'),(scene['goal'],'#cf3535','G')]:
        ax.scatter(*point,c=color,s=65,zorder=5);ax.annotate(label,point,xytext=(7,7),textcoords='offset points',fontsize=12,fontweight='bold')
    ax.set(xlim=(-.5,.5),ylim=(-.5,.5),xlabel='x',ylabel='y',title='PB2 candidate '+case['id']+' / fixed start and goal')
    ax.set_aspect('equal');ax.grid(alpha=.15);ax.legend(loc='lower left',fontsize=8,framealpha=.95)
    fig.tight_layout();fig.savefig(run/'map_routes.png',dpi=160);plt.close(fig)


def delivery_plot(run):
    report=read(run/'final_verification/summary.json')
    selected=report['selected'];flit='default_FLITSTAR_RULES_V2'
    fig,axes=plt.subplots(3,1,figsize=(10,9),sharex=True,gridspec_kw={'height_ratios':[1.3,1,1]})
    for planner,color,label in [(flit,'#079455','FLIT'),('defaultEITstar','#d26b14','EIT'),
        ('defaultFITstar','#176dc0','FIT'),('defaultRRTConnect','#8654af','RRTConnect')]:
        events=selected[planner]['repeats'][0]['events']
        times=[e['time'] for e in events]+[.15];costs=[e['cost'] for e in events]+[events[-1]['cost']]
        axes[0].step(times,costs,where='post',color=color,label=label,lw=2)
        axes[0].scatter(times[0],costs[0],s=20,color=color)
    seed=selected[flit]['seed'];ep=selected[flit]['repeats'][0]['model_episode']
    trace=read(run/'final_verification'/('flit_ep%s_s%s'%(ep,seed))/'0/trace.json')['frames']
    times=[];bs=[];old=1;kt=[];psi=[];ks=[];calls=0
    for r in trace:
        if r['time']>.15:
            break
        if r['batch_id']>old:
            times.append(r['time']);bs.append(r['B']);old=r['batch_id']
        if r['K_calls']>calls:
            kt.append(r['time']);psi.append(r['psi']);ks.append(r['requested_K']);calls=r['K_calls']
    axes[1].step(times+[.15],bs+[bs[-1]],where='post',color='#763fc1',lw=2,label='Actual adaptive batch commits')
    axes[1].scatter(times,bs,color='#763fc1',s=25)
    axes[2].step(kt,ks,where='post',color='#176dc0',lw=1.2,label='Requested K')
    twin=axes[2].twinx();twin.step(kt,psi,where='post',color='#079455',lw=1.3,label='Actual psiK')
    twin.set_ylabel('psiK',color='#079455');axes[2].set_ylabel('Requested K',color='#176dc0')
    axes[0].set_ylabel('Path cost');axes[1].set_ylabel('Adaptive B')
    axes[0].set_ylim(*read(run/'demo/flit.json')['experiment']['costPlotRange'])
    axes[1].set_ylim(min(bs)-5,max(bs)+12)
    axes[0].legend(ncol=4,loc='upper right',fontsize=9)
    axes[1].legend(loc='upper right',fontsize=9)
    axes[2].set_xlabel('Actual planning time / seconds')
    for ax in axes:
        ax.set_xlim(0,.15);ax.grid(alpha=.2)
    fig.suptitle('Fixed PB2 m009 / actual GUI data / first verification repeat',fontsize=12,y=.99)
    fig.tight_layout(rect=[0,0,1,.965]);fig.savefig(run/'verified_controls_and_cost.png',dpi=170);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args()
    run=BASE/'runs'/a.run;map_plot(run)
    if (run/'final_verification/summary.json').exists() and read(run/'final_verification/summary.json').get('all_data_gates_passed'):
        delivery_plot(run)
