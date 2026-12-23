"""Actual EGL GUI checks; Capture duration follows the common planning window and replay factor."""
import os,subprocess
from PIL import Image
import profile_d_trained as t
from map_search import BUILD,read,write,sha

def main():
 t.setup();root=t.RUN/'delivery';assert read(root/'final_verification.json')['all_passed']
 capture_seconds=round(t.WINDOW/.01+20)
 src=root/'ui_capture.cpp';text=src.read_text().replace('count()>45.', 'count()>%d.'%capture_seconds);src.write_text(text)
 subprocess.run(['g++','-std=c++17','-shared','-fPIC','-O2','-DHAVE_EIGEN','-DHAVE_EPOXY',str(src),'-o',str(root/'ui_capture.so'),'-I/usr/local/include','-I/usr/include/eigen3','-L/usr/local/lib','-lpango_display','-lpango_vars','-lpango_core','-lepoxy','-ldl'],check=True)
 out=root/'ui_checks';out.mkdir(exist_ok=True);rows=read(out/'verification.json')['runs'] if (out/'verification.json').exists() else []
 for label in ['rrtconnect','flit','fit','eit']:
  cfg=root/'demo'/(label+'.json');old=next((x for x in rows if x['algorithm']==label),None)
  if old and old['config_sha256']==sha(cfg) and (out/(label+'.png')).exists():continue
  rows=[x for x in rows if x['algorithm']!=label]
  env=dict(os.environ,PANGOLIN_WINDOW_URI='headless://',EGL_PLATFORM='surfaceless',LIBGL_ALWAYS_SOFTWARE='1',LD_PRELOAD=str(root/'ui_capture.so'),PA3_CAPTURE_PATH=str(out/label))
  done=subprocess.run([str(BUILD/'bin/visualization'),'-c',str(cfg)],cwd=BUILD,env=env,capture_output=True,text=True,timeout=capture_seconds+30)
  (out/(label+'.log')).write_text(done.stdout+done.stderr);assert done.returncode==0,done.stderr[-2000:]
  Image.open(out/(label+'.ppm')).save(out/(label+'.png'));rows.append(dict(algorithm=label,exit_code=0,image=str(out/(label+'.png')),config_sha256=sha(cfg)))
  write(out/'verification.json',dict(backend='EGL surfaceless software rendering',verification_only_preload=True,capture_after_wall_seconds=capture_seconds,production_binary_unchanged=True,desktop_session_inspected=False,image_review_complete=False,runs=rows))
  print('GUI',label,'PASS',flush=True)

if __name__=='__main__':main()
