import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
from prepare import digest, get


class Assets(unittest.TestCase):
    def test_hash_and_cache(self):
        with tempfile.TemporaryDirectory() as name:
            path=Path(name)/'sample'
            path.write_bytes(b'photo')
            self.assertEqual(get(path,'',digest(b'photo')),b'photo')
            with self.assertRaises(ValueError):
                get(path,'',digest(b'changed'))

    @patch('prepare.subprocess.check_output', return_value=b'too short')
    def test_reject_partial(self, _):
        with tempfile.TemporaryDirectory() as name:
            path=Path(name)/'block'
            with self.assertRaises(ValueError):
                get(path,'',span=(0,64))
            self.assertFalse(path.exists())

    def test_condition_mapping_and_uncertainty(self):
        from quality import predict
        p=predict(np.vstack((np.eye(9)*10, np.zeros(9))),1.)
        self.assertEqual([x['condition'] for x in p[:3]], ['raw','ripe','rotten'])
        self.assertEqual([p[i]['fruit'] for i in [0,3,6]], ['apple','banana','orange'])
        self.assertEqual(p[-1]['decision'],'ABSTAIN')

    def test_cross_split_duplication(self):
        from quality import audit
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            audit([dict(split=s,sha256='same') for s in ('train','test')])
