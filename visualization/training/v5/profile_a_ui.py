"""EGL window checks with a verification-only Play/capture preload helper."""
import os
import subprocess
from PIL import Image
import profile_a as n
from map_search import BUILD,read,write,sha


def main():
    proof=read(n.TRAIN/'final_verification.json');assert proof['all_passed']
    out=n.TRAIN/'ui_checks';out.mkdir(exist_ok=True)
    rows=read(out/'verification.json')['runs'] if (out/'verification.json').exists() else []
    for label in ['flit','eit','fit','rrtconnect']:
        old=next((r for r in rows if r['algorithm']==label),None)
        if old and old['config_sha256']==sha(n.TRAIN/'demo'/(label+'.json')) and (out/(label+'.png')).exists():
            continue
        rows=[r for r in rows if r['algorithm']!=label]
        env=dict(os.environ,PANGOLIN_WINDOW_URI='headless://',EGL_PLATFORM='surfaceless',
            LIBGL_ALWAYS_SOFTWARE='1',LD_PRELOAD=str(n.TRAIN/'ui_capture.so'),
            PA3_CAPTURE_PATH=str(out/label))
        done=subprocess.run([str(BUILD/'bin/visualization'),'-c',str(n.TRAIN/'demo'/(label+'.json'))],
            cwd=BUILD,env=env,capture_output=True,text=True,timeout=60)
        (out/(label+'.log')).write_text(done.stdout+done.stderr)
        assert done.returncode==0,done.stderr[-2000:]
        Image.open(out/(label+'.ppm')).save(out/(label+'.png'))
        rows.append(dict(algorithm=label,exit_code=done.returncode,image=str(out/(label+'.png')),
            config_sha256=sha(n.TRAIN/'demo'/(label+'.json'))))
        write(out/'verification.json',dict(backend='EGL surfaceless software rendering',
            verification_only_preload=True,production_binary_unchanged=True,
            desktop_session_inspected=False,image_review_complete=False,runs=rows))
        print('GUI',label,'PASS',flush=True)


if __name__=='__main__':main()
