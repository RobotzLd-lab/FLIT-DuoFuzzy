"""User entry point. Preflight never starts formal training."""
import argparse
import json


def main():
    parser=argparse.ArgumentParser(description='Scene-specific Fuzzy-DDPG training and verification')
    sub=parser.add_subparsers(dest='command',required=True)
    pre=sub.add_parser('preflight',help='Build, calibrate, test and run at most eight isolated no-gradient planning episodes')
    pre.add_argument('--resume-evidence',help='Finish postprocessing of eight saved smoke runs without more planning')
    status=sub.add_parser('status',help='Check whether the current implementation passed preflight')
    train=sub.add_parser('train',help='Start a fresh formal run (maximum 4096 episodes)')
    train.add_argument('--run',help='New output directory; must not exist')
    train.add_argument('--resume',help='Resume an existing run, preserving all prior artifacts')
    for command in (pre,status,train):
        command.add_argument('--config',help='Explicit training specification; defaults to historical PA8')
    train.add_argument('--until',type=int,help='Fresh scene bounded checkpoint review episode')
    train.add_argument('--finalize',action='store_true',help='Lock fresh scene candidate and run independent test')
    diagnostic=sub.add_parser('diagnose',help='Native parameter diagnostics before fresh training')
    diagnostic.add_argument('--config',required=True)
    optimize=sub.add_parser('optimize',help='Continue a compatible parent into a versioned optimization run')
    optimize.add_argument('--config',required=True)
    optimize.add_argument('--run',required=True)
    optimize.add_argument('--resume',action='store_true')
    for name in ('report','deploy'):
        p=sub.add_parser(name,help='Use the locked selected model from a completed training run')
        p.add_argument('--run',required=True)
    args=parser.parse_args()
    if getattr(args,'config',None) and args.command in ('preflight','status','train','diagnose'):
        from .src.common import config
        cfg=config(args.config)
        if cfg['version'] in ('pa4_fuzzy_ddpg_v1','pa16_fuzzy_ddpg_v1','pc4_fuzzy_ddpg_v1'):
            if cfg['version']=='pc4_fuzzy_ddpg_v1':
                from .src import pc4 as workflow
            elif cfg['version']=='pa16_fuzzy_ddpg_v1':
                from .src import pa16 as workflow
            else:
                from .src import pa4 as workflow
            if args.command=='preflight': workflow.preflight(args.config)
            elif args.command=='diagnose': workflow.diagnose(args.config)
            elif args.command=='status': print(json.dumps(workflow.require_ready(args.config)[0],indent=2))
            else:
                if args.run and args.resume: parser.error('--run and --resume are mutually exclusive')
                workflow.train(args.config,args.run,args.resume,args.until,args.finalize)
            return
        parser.error('Explicit --config fresh training is currently implemented for PA4/PA16/PC4 v1')
    if args.command=='preflight':
        from .src.preflight import preflight,finish_existing
        finish_existing(args.resume_evidence) if args.resume_evidence else preflight()
    elif args.command=='status':
        from .src.training import require_ready
        ready,calibration=require_ready()
        print(json.dumps({'ready_for_user_training':True,'evidence':ready['evidence_directory'],
                          'calibration':calibration},ensure_ascii=False,indent=2))
    elif args.command=='optimize':
        from .src.optimization import train as optimize
        optimize(args.config,args.run,args.resume)
    elif args.command=='train':
        if args.run and args.resume: parser.error('--run and --resume are mutually exclusive')
        from .src.training import train
        train(args.run,args.resume)
    else:
        from .src.delivery import deploy,report
        (deploy if args.command=='deploy' else report)(args.run)


if __name__=='__main__': main()
