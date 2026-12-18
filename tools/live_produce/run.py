"""Run an RGB-guided inbound sort with physical Panda finger contacts."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time

import mujoco as mj
import numpy as np
from PIL import Image

from fixture import build, FRUITS, BINS, SPEED
from record import Recorder, overview
from motion import contacts, World
from vision import observe, predict, intercept


def capture(renderer, world, path):
    renderer.update_scene(world.d,camera='inspection')
    rgb = renderer.render()
    Image.fromarray(rgb).save(path)
    return observe(rgb)


def train(scans, out):
    templates = {}
    for fruit in FRUITS:
        for quality in BINS:
            name = fruit+'_'+quality
            folder = out/name
            world = World(build(scans,folder,fruit,quality,0))
            samples = []
            with mj.Renderer(world.m,height=360,width=480) as renderer:
                world.move(2.5,[.39,0,.62])
                for i in range(5):
                    world.move(.9)
                    _, feature = capture(renderer,world,folder/f'{i}.png')
                    samples.append(feature)
            templates[name] = samples
            print(name,flush=True)
    np.savez(out/'templates.npz',**templates)


def policy(world, renderer, templates, out, report):
    world.move(2.5,[.39,0,.62])
    readings = []
    for i,delay in enumerate((1.1,2.7)):
        world.move(delay)
        pose, feature = capture(renderer,world,out/f'frame{i}.png')
        label, distance = predict(feature,templates)
        print(f'{world.d.time:.2f}s {label} handle {pose} distance {distance:.2f}',flush=True)
        readings.append((world.d.time,pose,label))
    target, velocity = intercept(readings,13.)
    fruit, quality = label
    bin_id, bx, by = BINS[quality]
    report.update(prediction=label,bin=bin_id,velocity=velocity.tolist(),intercept=target.tolist())
    x,y = target
    world.move(3.3,[x,y,.61])
    world.move(2.7,[x,y,.526])
    world.move(.2)
    world.move(.35,grip=0.)
    world.move(.5)
    forces = contacts(world.m,world.d)
    if min(forces.get(side+'_finger',0) for side in ('left','right')) < .2:
        raise ValueError(f'No bilateral grip {forces}')
    world.move(2.,[x,y,.62])
    world.move(.5)
    for u in np.linspace(.125,1.,8):
        world.move(.85,[x+(bx-x)*u,y+(by-y)*u,.62])
    world.move(.6)
    world.move(2.,[bx,by,.53])
    world.move(.5)
    world.move(.6,grip=.04)
    world.move(.5)
    world.move(2.,[bx,by,.62])
    world.move(.7)


def evaluate(world, truth, report):
    trace = np.array(world.trace)
    _,bx,by = BINS[truth[1]]
    tray = world.d.body('tray')
    diff = tray.xpos-[bx,by,.306]
    extent = np.abs(tray.xmat.reshape(3,3)) @ [.12,.09,.006]
    force = contacts(world.m,world.d).get('bin_'+BINS[truth[1]][0]+'_floor',0)
    travel = trace[0,1]-trace[trace[:,0]<12.5][-1,1]
    report.update(travel_m=travel,peak_z_m=max(trace[:,3]),final_xyz=tray.xpos.tolist(),floor_N=force)
    if not (report['prediction']==truth and travel>.17 and np.all(trace[(trace[:,0]>2)&(trace[:,0]<12),4]<0)
            and max(trace[:,3])>.38 and force>3 and abs(diff[2])<.002
            and np.all(abs(diff[:2])+extent[:2]<[.152,.122])
            and np.linalg.norm(world.d.qvel[9:])<.01 and min(world.d.qpos[7:9])>.035):
        raise ValueError('Sort failed physical or classification checks')
    report['status']='PASS'


def demo(args):
    out = args.out.resolve()
    world = World(build(args.scans,out,args.fruit,args.condition,args.seed))
    report = dict(status='FAIL',truth=[args.fruit,args.condition],seed=args.seed,speed=SPEED)
    viewer = nullcontext()
    if args.viewer:
        from mujoco.viewer import launch_passive
        viewer = launch_passive(world.m,world.d,show_left_ui=False,show_right_ui=False)
    try:
        with viewer as window, mj.Renderer(world.m,height=360,width=480) as renderer:
            recorder = Recorder(renderer,world,out,report) if args.record else None
            if window:
                overview(window.cam)
            start = time.monotonic()
            def display():
                if window and not window.is_running():
                    raise RuntimeError('Viewer closed')
                with window.lock() if window else nullcontext():
                    for i in range(10):
                        world.m.geom(f'stripe{i}').pos[0] = .30+(.035+.07*i+SPEED*world.d.time)%.70
                if window:
                    window.sync()
                    time.sleep(max(0,start+world.d.time-time.monotonic()))
                if recorder:
                    recorder()
            world.display = display
            try:
                with np.load(args.templates) as templates:
                    policy(world,renderer,dict(templates),out,report)
            finally:
                if recorder:
                    recorder.close()
            evaluate(world,report['truth'],report)
    except Exception as exc:
        report['error']=str(exc)
        raise
    finally:
        np.savetxt(out/'trace.csv',world.trace,delimiter=',',header='time,x,y,z,vx,force,left_N,right_N')
        (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(report,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--scans',type=Path,default=Path('results/produce/view02'))
    parser.add_argument('--train',action='store_true')
    parser.add_argument('--templates',type=Path,default=Path('results/live/train/templates.npz'))
    parser.add_argument('--fruit',choices=FRUITS,default='apple')
    parser.add_argument('--condition',choices=BINS,default='ripe')
    parser.add_argument('--seed',type=int,default=71)
    parser.add_argument('--record',action='store_true')
    parser.add_argument('--viewer',action='store_true')
    args=parser.parse_args()
    if args.train:
        train(args.scans,args.out)
    else:
        demo(args)
