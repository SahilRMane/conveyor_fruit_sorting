"""Generate the three-bin inbound ROS scene and train an assess-view RGB matcher."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.extend(str(TOOLS / name) for name in ('control_comparison','live_produce'))
from fixture import skin, BINS, FRUITS
from inbound import inbound_variant

LABELS = [f'{fruit}_{state}' for fruit in FRUITS for state in BINS]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def generate(source, scans, folder, label, seed, calibration=False):
    from scipy.spatial.transform import Rotation
    fruit, quality = label.split('_')
    scan = scans.resolve()/fruit
    folder.mkdir(parents=True)
    skin(scan/'skin.png',quality,seed).save(folder/'skin.png')
    for path, data in inbound_variant(dict(source_scene=source, fixture='red_clear'),folder).items():
        path.write_bytes(data)
    scene = ET.parse(folder/'scene-red.xml')
    props = ET.parse(folder/'props-red.xml')
    tray = props.find(".//body[@name='tray']")
    for geom in tray.findall('geom'):
        if geom.get('name','').startswith('fruit_'):
            if any(float(geom.get(key,1)) for key in ('mass','contype','conaffinity')):
                raise ValueError('Refusing to remove collision geometry')
            tray.remove(geom)
    assets = props.find('asset')
    ET.SubElement(assets,'texture',name='scan',type='2d',file=str(folder/'skin.png'))
    ET.SubElement(assets,'material',name='peel',texture='scan',specular='.15',shininess='.2')
    ET.SubElement(assets,'mesh',name='scan',file=str(scan/'fruit.obj'))
    yaw = np.random.default_rng(seed).uniform(-.085,.085)
    ET.SubElement(tray,'geom',name='fruit_visual_body',type='mesh',mesh='scan',material='peel',
                  rgba='1 1 1 1',pos='-.060 0 .0062',euler=f'0 0 {yaw}',group='2',
                  mass='0',contype='0',conaffinity='0')
    props.write(folder/'props-red.xml')
    include, = [e for e in scene.findall('include') if Path(e.get('file')).name=='bins.xml']
    bins = ET.parse(include.get('file'))
    extra = deepcopy(bins.find(".//body[@name='bin_a']"))
    extra.set('name','bin_c')
    extra.set('pos',f"{BINS['rotten'][1]} {BINS['rotten'][2]} 0")
    for g in extra.findall('geom'):
        g.set('name',g.get('name').replace('bin_a','bin_c'))
        g.set('rgba','.76 .22 .12 1')
    bins.find('worldbody').append(extra)
    bins.write(folder/'bins.xml')
    include.set('file',str(folder/'bins.xml'))
    scene.getroot().set('model','ROS inbound produce sorting')
    if calibration:
        # Nominal settled assess optical frame. Convert optical y-down to MuJoCo y-up.
        r = Rotation.from_quat([.65797249,.65796407,-.2589837,.25900372]).as_matrix()
        ET.SubElement(scene.find('worldbody'),'camera',name='reference',fovy='80',
                      pos='.550126 .079993 .579571',xyaxes=' '.join(map(str,np.r_[r[:,0],-r[:,1]])))
    scene.write(folder/'scene-red.xml')
    return folder/'scene-red.xml'


def feature(crop):
    if crop.dtype != np.uint8 or crop.ndim!=3 or crop.shape[2]!=3 or min(crop.shape[:2])<40:
        raise ValueError('Invalid wrist crop')
    return cv2.resize(crop,(16,16),interpolation=cv2.INTER_AREA).astype(np.float32)


class WristModel:
    def __init__(self, path):
        self.path = Path(path)
        self.sha = digest(path)
        with np.load(path,allow_pickle=False) as archive:
            if list(archive)!=LABELS:
                raise ValueError('Unexpected label ordering')
            self.samples = np.stack([archive[k] for k in LABELS])
        if self.samples.shape[2:]!=(16,16,3) or not np.isfinite(self.samples).all():
            raise ValueError('Invalid template set')

    def infer(self, crop):
        d = np.sqrt(np.mean((self.samples-feature(crop))**2,axis=(2,3,4))).min(axis=1)
        best, second = sorted(d)[:2]
        scores = np.exp(-(d.astype(float)-best)/2.)
        if best>35 or best>=.88*second:
            scores[:] = 1.
        return dict(probabilities=(scores/scores.sum()).tolist(),distances=d.tolist(),
                    class_ids=LABELS,model_sha256=self.sha)


def train(source,scans,out):
    import mujoco as mj
    from PIL import Image
    samples = {}
    for label in LABELS:
        samples[label] = []
        for seed in (0,7,23):
            folder = out/label/str(seed)
            scene = generate(source,scans,folder,label,seed,True)
            model = mj.MjModel.from_xml_path(str(scene))
            data = mj.MjData(model)
            mj.mj_resetDataKeyframe(model,data,model.key('home').id)
            with mj.Renderer(model,height=240,width=320) as renderer:
                for x in (.546,.548,.550):
                    # Only reference generation sets the free joint directly.
                    data.joint('tray_free_joint').qpos[:3] = [x,0,.30597]
                    mj.mj_forward(model,data)
                    renderer.update_scene(data,camera='reference')
                    rgb = renderer.render()
                    if x==.548:
                        Image.fromarray(rgb).save(folder/'assess.png')
                    samples[label].append(feature(rgb[40:126,183:266]))
        print(label,flush=True)
    np.savez(out/'weights.npz',**samples)
    (out/'model.json').write_text(json.dumps(dict(labels=LABELS,sha256=digest(out/'weights.npz'),
        seeds=[0,7,23],scope='Simulated wrist RGB template scores'),indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--scans',type=Path,default=Path('results/produce/view02'))
    parser.add_argument('--source',type=Path,default=Path('results/validation-04/physical/inspection/fixtures/late/fixtures/clear/scene-red.xml'))
    args = parser.parse_args()
    train(args.source,args.scans,args.out.resolve())
