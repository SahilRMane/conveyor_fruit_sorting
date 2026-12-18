"""Record simulated motion and the actual RGB evidence used for the decision."""
import subprocess

import cv2
import mujoco as mj
import numpy as np


def overview(camera):
    camera.lookat[:] = [.38,0,.36]
    camera.distance = 1.65
    camera.azimuth = 90
    camera.elevation = -47


class Recorder:
    def __init__(self, renderer, world, out, report):
        self.renderer, self.world, self.out, self.report = renderer, world, out, report
        self.camera = mj.MjvCamera()
        overview(self.camera)
        self.pipe = subprocess.Popen([
            'ffmpeg','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','720x400',
            '-r','10','-i','-','-threads','1','-c:v','libx264','-preset','veryfast','-crf','17',
            '-pix_fmt','yuv420p','-movflags','+faststart',str(out/'sort.mp4')],stdin=subprocess.PIPE)

    def __call__(self):
        now = self.world.d.time
        if round(now*50)%5:
            return
        frame = np.full((400,720,3),[18,30,43],np.uint8)
        self.renderer.update_scene(self.world.d,camera=self.camera)
        frame[20:380,:480] = self.renderer.render()
        def title(y,text,color=(230,237,239)):
            cv2.putText(frame,text,(496,y),cv2.FONT_HERSHEY_SIMPLEX,.51,color,1,cv2.LINE_AA)
        title(42,f'INBOUND    {now:05.1f} s')
        title(68,'Belt   15 mm/s  left')
        path = self.out/'frame1.png'
        if not path.exists():
            path = self.out/'frame0.png'
        if path.exists():
            rgb = cv2.imread(str(path))[:,:,::-1]
            frame[90:240,500:700] = cv2.resize(rgb[105:255,110:310],(200,150))
        title(265,'Overhead RGB')
        if 'prediction' in self.report:
            title(299,' / '.join(self.report['prediction']).upper(),(117,235,185))
            title(328,'Target bin   '+self.report['bin'].upper())
        else:
            title(299,'Observing...')
        self.pipe.stdin.write(frame.tobytes())

    def close(self):
        self.pipe.stdin.close()
        if self.pipe.wait():
            raise RuntimeError('Video encoding failed')
