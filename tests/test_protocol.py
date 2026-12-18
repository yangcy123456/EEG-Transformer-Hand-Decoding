import unittest
import json
from pathlib import Path
import numpy as np
from src.datasets.self_collected import jobs, MODELS, CANDIDATES, SEEDS
from src.evaluation.paired import paired, PUBLIC
from src.training.cli import outside

class ProtocolTest(unittest.TestCase):
    def test_design(self):
        config=json.loads((Path(__file__).resolve().parents[1]/'configs/protocol.json').read_text())
        grid=list(jobs())
        self.assertEqual(len(set(j.name for j in grid)),465)
        self.assertEqual(sum(j.mode=='inner' for j in grid),90)
        self.assertEqual(config['self_collected']['models'],MODELS)
        self.assertEqual(config['self_collected']['candidates'],CANDIDATES)
        self.assertEqual(config['seeds'],list(SEEDS))
        self.assertEqual(config['public_mi']['models'],PUBLIC)
        self.assertEqual(len(PUBLIC)*len(SEEDS),42)

    def test_bootstrap(self):
        s=np.array([1,1,2,2,2])
        diff=np.array([[1,1,0,0,0]]*3)
        result=paired(diff,s)
        self.assertEqual(result['change'],40)
        self.assertEqual((result['low'],result['high']),(0,100))
        self.assertEqual((result['up'],result['same'],result['down']),(1,1,0))
        self.assertEqual(result,paired(diff,s))

    def test_output_isolation(self):
        with self.assertRaises(SystemExit):
            outside(Path(__file__).parent/'private')

if __name__=='__main__':
    unittest.main()
