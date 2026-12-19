import unittest
from pathlib import Path
import tempfile
import sys
import numpy as np

from produce import LABELS, WristModel, feature, TOOLS
sys.path.insert(0,str(TOOLS.parent/'src/sorting_control/scripts'))
from produce_config import configure_produce, LABELS as ROUTES


class StationTests(unittest.TestCase):
    def test_routes(self):
        config = dict(bins={'bin_a':dict(index=0,center=[.45,.42,.3059]),'bin_b':dict(index=1)})
        configure_produce(config)
        self.assertEqual(LABELS,ROUTES)
        self.assertEqual(len(LABELS),9)
        self.assertEqual(config['bins']['bin_c']['index'],2)
        for label in LABELS:
            expected = {'raw':'bin_b','ripe':'bin_a','rotten':'bin_c'}[label.split('_')[1]]
            self.assertEqual(config['class_to_bin'][label],expected)

    def test_abstain_and_template_identity(self):
        with tempfile.TemporaryDirectory() as root:
            data = {label:np.full((2,16,16,3),20*i,dtype=np.float32) for i,label in enumerate(LABELS)}
            path = Path(root)/'weights.npz'
            np.savez(path,**data)
            model = WristModel(path)
            for value in (10,255):
                scores = model.infer(np.full((80,80,3),value,dtype=np.uint8))['probabilities']
                self.assertLess(max(scores),.8)
            self.assertGreater(model.infer(np.zeros((80,80,3),np.uint8))['probabilities'][0],.8)
            np.savez(path,**dict(reversed(list(data.items()))))
            with self.assertRaises(ValueError):
                WristModel(path)

    def test_invalid_crop(self):
        for image in (np.zeros((20,20,3),np.uint8),np.zeros((80,80,3)),np.zeros((80,80),np.uint8)):
            with self.assertRaises(ValueError):
                feature(image)
