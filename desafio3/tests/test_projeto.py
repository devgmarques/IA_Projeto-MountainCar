import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from ambiente import criar_env,FeaturesConv1D
from estudar_ppo import gae,objetivo_clip

class Testes(unittest.TestCase):
    def test_historico_causal_reset(self):
        env=criar_env();s,_=env.reset(seed=1)
        self.assertEqual(s.shape,(2,8));np.testing.assert_array_equal(s[:,0],s[:,-1])
        old=s.copy();new,r,_,_,_=env.step(2)
        np.testing.assert_array_equal(new[:,:-1],old[:,1:]);self.assertEqual(r,-1)
        again,_=env.reset(seed=1);np.testing.assert_array_equal(s,again)
        self.assertTrue(env.observation_space.contains(new));env.close()
    def test_conv_aprende(self):
        env=criar_env();net=FeaturesConv1D(env.observation_space)
        out=net(torch.randn(4,2,8));self.assertEqual(out.shape,(4,64))
        out.sum().backward();self.assertGreater(net.rede[0].weight.grad.abs().sum().item(),0);env.close()
    def test_gae_terminal_timeout(self):
        a,_=gae(np.array([-1.,-1.]),np.array([2.,2.]),np.array([9.,9.]),np.array([1.,0.]),np.array([1.,1.]))
        np.testing.assert_allclose(a,[-3,5.91])
    def test_clip_dois_sinais(self):
        x=objetivo_clip(torch.log(torch.tensor([1.5,.5])),torch.zeros(2),torch.tensor([1.,-1.]))
        self.assertAlmostEqual(x.item(),.2,places=5)
if __name__=='__main__':unittest.main()
