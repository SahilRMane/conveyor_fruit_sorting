"""Build the three-bin demo from exported, UV-mapped scans."""
from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parents[2]/'src/sorting_description/mujoco/static_grasp'
BINS = {'ripe': ('a', .45, .42), 'raw': ('b', .45, -.42), 'rotten': ('c', .11, .42)}
FRUITS = ('apple', 'banana', 'orange')
SPEED = -.015
CAM_X = .65
CAM_Z = 1.21
FOV = 28


def skin(source, condition, seed):
    image = Image.open(source).convert('RGB')
    if condition == 'ripe':
        return image
    rng = np.random.default_rng(seed)
    rgb = np.asarray(image, dtype=np.float32)
    light = rgb.max(2, keepdims=True)
    def noise(n):
        plane = Image.fromarray(rng.random((n,n), dtype=np.float32))
        return np.asarray(plane.resize(image.size, Image.Resampling.BICUBIC))[:,:,None]
    field = .65*noise(12) + .25*noise(60) + .1*noise(240)
    if condition == 'raw':
        rgb = .15*rgb + light * [.49,.81,.11] * (.7+.45*field)
    elif condition == 'rotten':
        bruise = np.clip((field-.32)*4, 0, 1)
        rgb = rgb*(1-bruise)*.75 + light*bruise*[.235,.123,.065]
    else:
        raise ValueError(condition)
    return Image.fromarray(rgb.clip(0,255).astype('uint8'))


def build(scans, out, fruit, condition, seed):
    out = out.resolve()
    out.mkdir(parents=True)
    scan = scans.resolve()/fruit
    skin(scan/'skin.png', condition, seed).save(out/'peel.png')
    scene = ET.parse(BASE/'scene_camera_m3d_red_clear.xml')
    scene.getroot().set('model','Inbound produce sorting')
    robot, props, bins = [ET.parse(BASE/e.get('file')) for e in scene.findall('include')]
    for include, tree in zip(scene.findall('include'), (robot, props, bins)):
        include.set('file', str(out/Path(include.get('file')).name))
    compiler = robot.find('compiler')
    compiler.set('meshdir', str((BASE/compiler.get('meshdir')).resolve()))
    home = robot.find(".//key[@name='home']")
    q = home.get('qpos').split()
    q[9] = '.73'
    home.set('qpos',' '.join(q))
    tray = props.find(".//body[@name='tray']")
    tray.set('pos','.73 0 .307')
    for geom in tray.findall('geom'):
        if geom.get('name','').startswith('fruit_'):
            if any(float(geom.get(key,1)) for key in ('mass','contype','conaffinity')):
                raise ValueError('Physical fruit geometry')
            tray.remove(geom)
    assets = props.find('asset')
    ET.SubElement(assets,'texture',name='scan',type='2d',file=str(out/'peel.png'))
    ET.SubElement(assets,'material',name='peel',texture='scan',specular='.15',shininess='.2')
    ET.SubElement(assets,'mesh',name='scan',file=str(scan/'fruit.obj'))
    visual = dict(mass='0',contype='0',conaffinity='0',group='2')
    ET.SubElement(tray,'geom',name='fruit_visual_body',rgba='1 1 1 1',type='mesh',mesh='scan',
                  material='peel',euler=f'0 0 {np.random.default_rng(seed).uniform(-.085,.085)}',pos='-.060 0 .0062',**visual)
    c = deepcopy(bins.find(".//body[@name='bin_a']"))
    c.set('name','bin_c')
    c.set('pos','.11 .42 0')
    for geom in c.findall('geom'):
        geom.set('name',geom.get('name').replace('bin_a','bin_c'))
        geom.set('rgba','.76 .22 .12 1')
    bins.find('worldbody').append(c)
    world = scene.find('worldbody')
    ET.SubElement(world,'camera',name='inspection',pos=f'{CAM_X} 0 {CAM_Z}',fovy=str(FOV))
    for side in (-1,1):
        ET.SubElement(world,'geom',type='box',pos=f'.65 {side*.205} .3001',
                      size='.35 .045 .0001',rgba='.48 .51 .54 1',**visual)
    for i in range(10):
        ET.SubElement(world,'geom',name=f'stripe{i}',type='box',pos=f'{.335+.07*i} 0 .3001',
                      size='.0015 .16 .0001',rgba='.39 .43 .45 1',**visual)
    for include, tree in zip(scene.findall('include'), (robot, props, bins)):
        tree.write(include.get('file'))
    scene.write(out/'scene.xml')
    return out/'scene.xml'
