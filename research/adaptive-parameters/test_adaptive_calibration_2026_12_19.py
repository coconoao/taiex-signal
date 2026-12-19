#!/usr/bin/env python3
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import adaptive_calibration_2026_12_19 as ac

class TestAdaptive(unittest.TestCase):
    def test_no_future_leakage(self):
        preds=[0.01,-0.02,0.005,0.03,-0.01]*20
        ys=[0.02,-0.01,0.0,0.01,-0.02]*20
        out1,_=ac.adaptive_preds(preds,ys)
        ys2=ys.copy(); ys2[50]=5.0  # 竄改未來
        out2,_=ac.adaptive_preds(preds,ys2)
        self.assertEqual(out1[:51],out2[:51])  # t<=50 不受 y50 影響
    def test_prior_at_start(self):
        out,thetas=ac.adaptive_preds([0.02],[0.0])
        self.assertEqual(out,[0.02]); self.assertEqual(thetas,[(0.0,1.0)])
    def test_clips(self):
        preds=[0.01]*300; ys=[0.05]*300  # 系統性低估，b 應被夾住
        _,thetas=ac.adaptive_preds(preds,ys)
        self.assertTrue(all(0.5<=b<=1.5 and abs(a)<=0.003 for a,b in thetas))
    def test_recovers_scale(self):
        import random
        rng=random.Random(1); preds=[rng.gauss(0,0.01) for _ in range(600)]
        ys=[1.3*p+rng.gauss(0,0.002) for p in preds]
        _,thetas=ac.adaptive_preds(preds,ys)
        self.assertGreater(thetas[-1][1],1.1)
if __name__=="__main__":
    unittest.main(verbosity=2)

import adaptive_rls_2026_12_19 as ar
class TestRLS(unittest.TestCase):
    def test_no_future_leakage(self):
        X=[[0.1*i-0.5, 0.2] for i in range(50)]; y=[0.01]*50
        out1,_,_=ar.rls_preds(X,y,burn_in=10)
        y2=y.copy(); y2[30]=5.0
        out2,_,_=ar.rls_preds(X,y2,burn_in=10)
        self.assertEqual(out1[:31],out2[:31])
    def test_learns_coefficient(self):
        import random
        rng=random.Random(2)
        X=[[rng.gauss(0,1)] for _ in range(800)]
        y=[0.01*x[0]+rng.gauss(0,0.002) for x in X]
        out,_,_=ar.rls_preds(X,y)
        self.assertLess(ac.mae(out[500:],y[500:]), ac.mae([0.0]*300,y[500:]))

import adaptive_hedge_2026_12_19 as ah
class TestHedge(unittest.TestCase):
    def test_no_future_leakage(self):
        preds=[0.01,-0.02]*50; ys=[0.02,-0.01]*50
        out1,_=ah.hedge_preds(preds,ys)
        ys2=ys.copy(); ys2[60]=5.0
        out2,_=ah.hedge_preds(preds,ys2)
        self.assertEqual(out1[:61],out2[:61])
    def test_weights_sum_one(self):
        _,w=ah.hedge_preds([0.01]*10,[0.0]*10)
        self.assertTrue(all(abs(sum(x)-1)<1e-9 for x in w))
