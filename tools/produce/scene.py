"""Generate textured, visual-only fruit for independent MuJoCo RGB experiments."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image
import trimesh

from prepare import FRUITS, HERE, digest

BASE = HERE.parents[1]/'src/sorting_description/mujoco/static_grasp'
MODELS = {'apple': ('food_apple_01.gltf','apple_50k_uv.001',.071),
          'banana': ('bananas.gltf','mesh.007',.138),
          'orange': ('orange-original.glb','textured.030-Mesh',.071)}


def export(root, out, fruit):
    name, part, width = MODELS[fruit]
    scene = trimesh.load_scene(root/name)
    mesh = scene.geometry[part] if len(scene.geometry)>1 else next(iter(scene.geometry.values()))
    vertices = mesh.vertices.copy()
    # glTF uses Y-up. Place the long banana axis along the tray width.
    vertices = np.stack((vertices[:,0], -vertices[:,2], vertices[:,1]), axis=1)
    vertices -= (vertices.max(0)+vertices.min(0))/2
    vertices *= width / np.ptp(vertices,axis=0).max()
    vertices[:,2] -= vertices[:,2].min()
    with (out/'fruit.obj').open('x') as stream:
        np.savetxt(stream,vertices,fmt='v %.9g %.9g %.9g')
        np.savetxt(stream,mesh.visual.uv,fmt='vt %.9g %.9g')
        for face in mesh.faces+1:
            stream.write('f '+' '.join(f'{i}/{i}' for i in face)+'\n')
    texture = mesh.visual.material.baseColorTexture.convert('RGB')
    texture.thumbnail((1024,1024))
    texture.save(out/'skin.png')


def generate(root, out, fruit, source):
    out.mkdir(parents=True)
    export(root, out, fruit)
    tree = ET.parse(source)
    for include in tree.findall('include'):
        path = (source.parent/include.get('file')).resolve()
        include.set('file',str(path))
        if path.name.startswith('panda'):
            robot = ET.parse(path)
            compiler = robot.find('compiler')
            compiler.set('meshdir',str((path.parent/compiler.get('meshdir')).resolve()))
            robot.write(out/'robot.xml')
            include.set('file',str(out/'robot.xml'))
        elif path.name.startswith('props'):
            props = ET.parse(path)
            tray = props.find(".//body[@name='tray']")
            for geom in list(tray.findall('geom')):
                if geom.get('name','').startswith('fruit_'):
                    if any(float(geom.get(key,1)) for key in ('mass','contype','conaffinity')):
                        raise ValueError('Refusing to remove physical geometry')
                    tray.remove(geom)
            assets = props.find('asset')
            ET.SubElement(assets,'texture',name='scan',type='2d',file=str(out/'skin.png'))
            ET.SubElement(assets,'material',name='peel',texture='scan',specular='.15',shininess='.2')
            ET.SubElement(assets,'mesh',name='scan',file=str(out/'fruit.obj'))
            ET.SubElement(tray,'geom',name='fruit_visual_body',rgba='1 1 1 1',type='mesh',mesh='scan',material='peel',
                          pos='-.060 0 .0062',mass='0',contype='0',conaffinity='0',group='2')
            props.write(out/'props.xml')
            include.set('file',str(out/'props.xml'))
    tree.write(out/'scene.xml')
    return out/'scene.xml'


def render(path, out):
    model = mj.MjModel.from_xml_path(str(path))
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model,data,mj.mj_name2id(model,mj.mjtObj.mjOBJ_KEY,'home'))
    mj.mj_forward(model,data)
    camera=mj.MjvCamera()
    camera.lookat[:] = data.geom('fruit_visual_body').xpos
    camera.distance=.255
    camera.elevation=-50
    camera.azimuth=25
    with mj.Renderer(model,height=360,width=480) as renderer:
        for i,angle in enumerate([25, 155, 270]):
            camera.azimuth=angle
            renderer.update_scene(data,camera=camera)
            Image.fromarray(renderer.render()).save(out/f'view-{i}.png')
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--source',type=Path,default=BASE/'scene_camera_m3d_red_clear.xml')
    args=parser.parse_args()
    for name, (_, expected) in json.loads((HERE/'scans.json').read_text()).items():
        if digest((args.root/name).read_bytes())!=expected:
            raise ValueError(name)
    original=mj.MjModel.from_xml_path(str(args.source))
    for fruit in FRUITS:
        folder=args.out.resolve()/fruit
        path=generate(args.root,folder,fruit,args.source)
        model=render(path,folder)
        for key in ('body_mass','body_inertia','key_qpos','jnt_range'):
            np.testing.assert_allclose(getattr(model,key),getattr(original,key),atol=1e-10)
        print(fruit,path)


if __name__=='__main__':
    main()
