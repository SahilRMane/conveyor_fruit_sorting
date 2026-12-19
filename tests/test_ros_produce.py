"""The extra floor must be present, carried and exclusively selected."""
from pathlib import Path
import sys
import unittest

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'/name/'scripts') for name in ('sorting_control','sorting_perception')]
from camera_scene import SUPPORT_CONTACT_IDS, TRAY_IDS
from camera_scene_checks import collision_allowed
from produce_config import add_bin_c
from publish_static_fixtures import scene_message
from sort_core import placement_scene

BASE = yaml.safe_load((ROOT/'src/sorting_control/config/m3b.yaml').read_text())


class ProduceSceneTests(unittest.TestCase):
    def test_third_floor_requires_fixture_and_load(self):
        template = scene_message()
        with self.assertRaises(RuntimeError):
            placement_scene(template,[0]*4,BASE,True,np.eye(4),False,'bin_c_floor')
        add_bin_c(template)
        with self.assertRaises(RuntimeError):
            placement_scene(template,[0]*4,BASE,True,None,False,'bin_c_floor')
        with self.assertRaises(ValueError):
            add_bin_c(template)

    def test_third_bin_permissions_do_not_leak(self):
        template = scene_message()
        add_bin_c(template)
        objects = {o.id:o for o in template.world.collision_objects}
        self.assertEqual(len(objects),29)
        position = objects['bin_c_floor'].primitive_poses[0].position
        np.testing.assert_allclose([position.x,position.y,position.z],[.11,.42,.285])
        scene = placement_scene(template,[0]*4,BASE,True,np.eye(4),False,'bin_c_floor')
        for part in TRAY_IDS:
            for floor in ('bin_a_floor','bin_b_floor','bin_c_floor','support_surface'):
                self.assertEqual(collision_allowed(scene.allowed_collision_matrix,part,floor),
                                 floor=='bin_c_floor' and part in SUPPORT_CONTACT_IDS)
