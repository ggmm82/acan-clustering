import unittest
import importlib.util
import numpy as np

@unittest.skipUnless(importlib.util.find_spec('torch'),'Torch required')
class UnifiedRoutingTests(unittest.TestCase):
    def test_numpy_torch_router_parity_and_differentiability(self):
        import torch
        from acan.core.variational import solve
        torch.set_num_threads(1)
        rng=np.random.default_rng(42)
        x=rng.uniform(.1,.9,(5,4))
        state=dict(anchors=rng.uniform(.1,.9,(3,4)),omega=np.ones((1,4)),root=np.full((1,4),.5),den=np.full((1,4),.5))
        expected=solve(x,state,3)
        tensor=torch.tensor(x,requires_grad=True)
        actual=solve(tensor,state,3)
        np.testing.assert_allclose(expected['T'],actual['T'].detach(),atol=1e-10)
        actual['T'].square().sum().backward()
        plus,minus=x.copy(),x.copy();plus[0,0]+=1e-5;minus[0,0]-=1e-5
        finite_difference=((solve(plus,state,3)['T']**2).sum()-(solve(minus,state,3)['T']**2).sum())/2e-5
        self.assertAlmostEqual(float(tensor.grad[0,0]),finite_difference,delta=2e-5)
        self.assertTrue(all(b['energy']>=a['energy'] for a,b in zip(actual['history'],actual['history'][1:])))


