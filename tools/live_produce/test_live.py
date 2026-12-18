import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

from fixture import build, BINS
from vision import observe, predict, intercept


class LiveTest(unittest.TestCase):
    def test_only_visual_fruit_changes_and_third_physical_bin(self):
        with TemporaryDirectory() as root:
            scans = Path(root)
            (scans/'apple').mkdir()
            Image.new('RGB',(16,16),'red').save(scans/'apple/skin.png')
            path = build(scans,scans/'scene','apple','rotten',23)
            _,props,bins = [ET.parse(e.get('file')) for e in ET.parse(path).findall('include')]
            fruit, = [g for g in props.iter('geom') if g.get('name','').startswith('fruit_')]
            self.assertEqual(fruit.get('type'),'mesh')
            for key in ('mass','contype','conaffinity'):
                self.assertEqual(fruit.get(key),'0')
            for name,x,y in BINS.values():
                body = bins.find(f".//body[@name='bin_{name}']")
                self.assertEqual(list(map(float,body.get('pos').split())),[x,y,0.])
                self.assertEqual(len(body.findall('geom')),5)

    def test_missing_duplicate_and_valid_marker(self):
        rgb = np.zeros((360,480,3),dtype=np.uint8)
        with self.assertRaises(ValueError):
            observe(rgb)
        rgb[162:198,234:246]=[255,0,255]
        pose,_ = observe(rgb)
        np.testing.assert_allclose(pose,[.65,0])
        rgb[162:198,256:268]=[255,0,255]
        with self.assertRaises(ValueError):
            observe(rgb)

    def test_ambiguous_or_distant_match(self):
        a = np.zeros((16,10,3))
        templates = {'apple_raw':[a],'orange_raw':[a+100]}
        self.assertEqual(predict(a,templates)[0],['apple','raw'])
        for value in (50,200,np.nan):
            with self.assertRaises(ValueError):
                predict(a+value,templates)

    def test_tracking_guards(self):
        first = (3.,np.array([.685,0]),'apple')
        second = (6.,np.array([.64,0]),'apple')
        np.testing.assert_allclose(intercept([first,second],13.)[0],[.535,0])
        for bad in ((6.,second[1],'banana'),(6.,first[1],'apple'),first,
                    (6.,np.array([.64,.01]),'apple')):
            with self.assertRaises(ValueError):
                intercept([first,bad],13.)
