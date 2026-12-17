import json
import sqlite3
import unittest

import numpy as np
import torch

from cupt.ringdown import estimate, simulate
from database.ingest import create, ingest
from forecast.data import split, synthetic, windows
from forecast.train import train
from graphics.raster import triangle
from knowledge_graph.lineage import TRIPLES, ancestors
from network.framing import Decoder, encode
from numerics.rk4 import integrate


class Labs(unittest.TestCase):
    def test_cumulative_targets(self):
        x, y = windows(torch.arange(10))[0]
        self.assertEqual(x.tolist(), list(range(6)))
        self.assertEqual(y.tolist(), [6, 13, 30])

    def test_no_leakage(self):
        data = synthetic(120)
        data[84:] = 9999
        parts, lo, scale = split(data)
        self.assertEqual([len(p) for p in parts], [75, 3, 15])
        self.assertTrue((lo + scale < 9999).all())

    def test_training(self):
        torch.set_num_threads(1)
        (a, b, c), _, _ = split(synthetic(120))
        model = train(a, b, epochs=2)
        with torch.no_grad():
            pred = model(c.tensors[0])
        self.assertEqual(pred.shape, (15, 3, 2, 16, 8))
        self.assertTrue(torch.isfinite(pred).all())

    def test_every_split(self):
        wire = encode(b"left") + encode(b"right")
        for cut in range(len(wire)+1):
            d = Decoder()
            self.assertEqual(d.feed(wire[:cut]) + d.feed(wire[cut:]), [b"left", b"right"])
            d.finish()
        with self.assertRaises(ValueError):
            Decoder().feed(bytes([255, 255]))

    def test_atomic_batch(self):
        db = create()
        self.addCleanup(db.close)
        frame = encode(json.dumps(dict(sensor=1, ms=100, speed=10)).encode())
        with self.assertRaises(EOFError):
            ingest(db, [frame, frame[:-1]])
        with self.assertRaises(sqlite3.IntegrityError):
            ingest(db, [frame, frame])
        self.assertEqual(db.execute("SELECT COUNT(*) FROM reading").fetchone(), (0,))
        ingest(db, [frame, encode(b'{"sensor":1,"ms":150,"speed":20}')])
        self.assertEqual(db.execute("SELECT mm_s2 FROM acceleration").fetchone(), (200,))

    def test_provenance(self):
        edges = TRIPLES + [("dataset", "derivedFrom", "weighted score")]
        nodes = ancestors(edges, "weighted score")
        self.assertEqual(nodes, ["classifier", "dataset", "predictions", "test labels", "training split"])

    def test_fourth_order(self):
        errors = []
        for n in [10, 20]:
            result = integrate(lambda t, y: -y, [1], np.linspace(0, 1, n+1))
            errors.append(abs(result[-1, 0] - np.exp(-1)))
        self.assertTrue(15 < errors[0] / errors[1] < 18)

    def test_ringdown(self):
        t = np.arange(0, 20, .01)
        rate, period, _ = estimate(t, simulate(t, .08, .85))
        self.assertAlmostEqual(rate, .08, places=3)
        self.assertAlmostEqual(period, 2*np.pi / np.sqrt(9.81/.85 - .08**2), places=2)

    def test_depth(self):
        color = np.zeros((4, 4, 3), dtype=np.uint8)
        depth = np.full((4, 4), np.inf)
        for z in [2, 1, 3]:
            triangle(color, depth, [(-1,-1,z), (4,0,z), (0,4,z)], [[z,0,0]]*3)
        self.assertEqual(color[0, 0, 0], 1)
        self.assertTrue(np.isinf(depth[3, 3]))
