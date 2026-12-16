"""Watch, manually control, or export the spatial ward simulation."""
from __future__ import annotations
import argparse
from pathlib import Path
import shutil
import subprocess
import numpy as np
from PIL import Image
from .hospital_2d import (WardConfig, HospitalWardEnv, dispatch_action, run_episode, render_snapshot,
                         WAIT,UP,DOWN,LEFT,RIGHT,SERVICE)


def ffmpeg_path():
    binary=shutil.which("ffmpeg")
    if binary:
        return binary
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as exc:
        raise RuntimeError("Video export needs ffmpeg. Install it or run: pip install imageio-ffmpeg") from exc


def write_video(records,destination,fps=16):
    destination=Path(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    frame=render_snapshot(records[0])
    h,w=frame.shape[:2]
    command=[ffmpeg_path(),"-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24",
             "-s",f"{w}x{h}","-r",str(fps),"-i","-","-an","-c:v","libx264",
             "-preset","fast","-crf","23","-pix_fmt","yuv420p","-movflags","+faststart",str(destination)]
    process=subprocess.Popen(command,stdin=subprocess.PIPE,stderr=subprocess.PIPE)
    try:
        for snapshot in records:
            process.stdin.write(np.ascontiguousarray(render_snapshot(snapshot)).tobytes())
        for _ in range(fps*2):
            process.stdin.write(np.ascontiguousarray(render_snapshot(records[-1])).tobytes())
        process.stdin.close()
        error=process.stderr.read().decode()
        if process.wait()!=0:
            raise RuntimeError(error)
    except Exception:
        process.kill()
        process.wait()
        raise
    return destination


def watch(meaning,theta,seed,manual=False,cfg=None):
    import matplotlib.pyplot as plt
    if manual:
        # Reserve these keys for environment actions, including S/Space.
        for setting in ("keymap.save","keymap.back","keymap.forward"):
            plt.rcParams[setting]=[]
    env=HospitalWardEnv(meaning,theta,cfg,render_mode="human")
    env.reset(seed=seed)
    env.render()
    if manual:
        keymap={"up":UP,"down":DOWN,"left":LEFT,"right":RIGHT," ":SERVICE,"s":SERVICE,".":WAIT}
        print("Arrow keys move; Space/S serves the room; . waits. Close the window to exit.")
        def on_key(event):
            if event.key in keymap and env.t<env.cfg.horizon:
                env.step(keymap[event.key])
                env.render()
        env._figure.canvas.mpl_connect("key_press_event",on_key)
        plt.ioff()
        plt.show(block=True)
    else:
        while env.t<env.cfg.horizon and plt.fignum_exists(env._figure.number):
            env.step(dispatch_action(env))
            env.render()
        plt.ioff()
        plt.show(block=True)
    env.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meaning",choices=("m0","m1","m2"),default="m1")
    parser.add_argument("--theta",type=float,default=1.)
    parser.add_argument("--seed",type=int,default=7)
    parser.add_argument("--beds", type=int, choices=(1, 2, 3), default=WardConfig.patients_per_room)
    parser.add_argument("--scope", choices=("room", "robot"), default="room")
    parser.add_argument("--human",action="store_true",help="Open a live simulation window")
    parser.add_argument("--manual",action="store_true",help="Use keyboard actions in a live window")
    parser.add_argument("--video",default=None,help="Export an MP4")
    parser.add_argument("--png",default=None,help="Export the step-100 frame")
    args=parser.parse_args()
    cfg = WardConfig(patients_per_room=args.beds, quiet_scope=args.scope)
    if args.human or args.manual:
        watch(args.meaning,args.theta,args.seed,args.manual,cfg)
        return
    summary,records=run_episode(args.meaning,args.theta,args.seed,cfg,record=True)
    print(summary)
    if args.video:
        print(write_video(records,args.video))
    if args.png:
        Image.fromarray(render_snapshot(records[min(100,len(records)-1)])).save(args.png)
    if not args.video and not args.png:
        print("Use --human to watch live, or --video ward.mp4 to export the animation.")


if __name__=="__main__":
    main()