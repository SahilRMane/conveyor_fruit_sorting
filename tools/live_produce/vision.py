"""Calibrated RGB-only handle tracking and simulated appearance recognition."""
import cv2
import numpy as np
from fixture import CAM_X, CAM_Z, FOV

FOCAL = 180 / np.tan(np.deg2rad(FOV/2))


def observe(rgb):
    if rgb.shape != (360,480,3) or rgb.dtype != np.uint8:
        raise ValueError('Expected 480x360 RGB')
    r,g,b = rgb.transpose(2,0,1)
    y,x = np.where((r>140)&(b>140)&(g<85))
    if not 360 < x.size < 640 or np.ptp(x)>15 or not 33 <= np.ptp(y)<=40:
        raise ValueError('Unreliable handle')
    scale = (CAM_Z-.431)/FOCAL
    hx,hy = CAM_X+(x.mean()-239.5)*scale, (179.5-y.mean())*scale
    # Back-project the tray-relative fruit region at nominal peel height.
    scale = (CAM_Z-.36)/FOCAL
    u,v = round(239.5+(hx-.06-CAM_X)/scale), round(179.5-hy/scale)
    patch = rgb[v-65:v+65,u-38:u+38]
    if patch.shape != (130,76,3):
        raise ValueError('Cropped fruit')
    return np.array([hx,hy]), cv2.resize(patch,(10,16),interpolation=cv2.INTER_AREA).astype(float)


def predict(feature, templates):
    distances = sorted((min(np.sqrt(np.mean((feature-s)**2)) for s in samples), label)
                       for label,samples in templates.items())
    best, second = distances[:2]
    if not np.isfinite([best[0],second[0]]).all() or best[0]>35 or best[0]>=.88*second[0]:
        raise ValueError('Uncertain appearance')
    return best[1].split('_'), float(best[0])


def intercept(observations, closure):
    (t0, a, lab0), (t1, b, lab1) = observations
    if lab0 != lab1 or not t0<t1<closure or closure-t1>9:
        raise ValueError('Inconsistent observations')
    velocity = (b-a)/(t1-t0)
    target = b + velocity*(closure-t1)
    if not (-.018<velocity[0]<-.012 and abs(velocity[1])<.001 and
            .51<target[0]<.56 and abs(target[1])<.005):
        raise ValueError('Unsafe intercept')
    return target,velocity
