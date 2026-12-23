"""Open one owned demo window, capture only that window, close only our process."""
import argparse,ctypes,json,re,subprocess,sys,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=True)
root=Path(__file__).resolve().parents[3]
def windows():
 s=subprocess.run(['xwininfo','-root','-tree'],capture_output=True,text=True,check=True).stdout
 return set(re.findall(r'^\s*(0x[0-9a-f]+) "PDT Interactive Visualizer"',s,re.M))
before=windows();log=(a.out/'window.log').open('w')
proc=subprocess.Popen([str(root/'ompl/pdt/build-fuzzy/bin/visualization'),'-c',str(a.config.resolve())],cwd=root/'ompl/pdt/build-fuzzy',stdout=log,stderr=log)
x=ctypes.CDLL('libX11.so.6');x.XOpenDisplay.argtypes=[ctypes.c_char_p];x.XOpenDisplay.restype=ctypes.c_void_p
display=x.XOpenDisplay(None)
x.XRaiseWindow.argtypes=[ctypes.c_void_p,ctypes.c_ulong];x.XFlush.argtypes=[ctypes.c_void_p]
x.XCloseDisplay.argtypes=[ctypes.c_void_p]
xt=ctypes.CDLL('libXtst.so.6');xt.XTestFakeMotionEvent.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_ulong]
xt.XTestFakeButtonEvent.argtypes=[ctypes.c_void_p,ctypes.c_uint,ctypes.c_int,ctypes.c_ulong]
try:
 own=set()
 for _ in range(100):
  if proc.poll() is not None:raise RuntimeError('Visualizer exited; inspect window.log')
  own=windows()-before
  if own:break
  time.sleep(.1)
 if len(own)!=1:raise RuntimeError('Cannot uniquely identify the owned visualizer window')
 window=next(iter(own));x.XRaiseWindow(display,int(window,16));x.XFlush(display)
 print('OWN_WINDOW',window,flush=True)
 for line in sys.stdin:
  cmd=json.loads(line)
  if cmd['action']=='capture':
   path=a.out/cmd['file'];subprocess.run(['import','-window',window,str(path)],check=True);print('CAPTURE',str(path),flush=True)
  elif cmd['action']=='click':
   info=subprocess.run(['xwininfo','-id',window],capture_output=True,text=True,check=True).stdout
   left=int(re.search(r'Absolute upper-left X:\s*(-?\d+)',info)[1]);top=int(re.search(r'Absolute upper-left Y:\s*(-?\d+)',info)[1])
   xt.XTestFakeMotionEvent(display,-1,left+cmd['x'],top+cmd['y'],0)
   xt.XTestFakeButtonEvent(display,1,1,0);xt.XTestFakeButtonEvent(display,1,0,0);x.XFlush(display);print('CLICKED',flush=True)
  elif cmd['action']=='quit':break
finally:
 if proc.poll() is None:proc.terminate()
 try:proc.wait(timeout=5)
 except subprocess.TimeoutExpired:proc.kill();proc.wait()
 x.XCloseDisplay(display);log.close()
