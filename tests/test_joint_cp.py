"""The joint adapters must share values, derivatives and causal CP mechanics."""
import importlib.util
import unittest
import copy
import numpy as np

LM=all(importlib.util.find_spec(name) for name in ('torch','transformers'))


@unittest.skipUnless(LM,'LM dependencies required')
class JointCPTests(unittest.TestCase):
    def test_joint_core_numpy_torch_values_and_gradients_agree(self):
        import torch
        from acan.algebra import concept_step,prediction_cp_objective
        from acan.core.supervised import objective,probabilities
        torch.set_num_threads(1)
        rng=np.random.default_rng(4)
        x=np.column_stack([rng.uniform(.1,.9,(7,3)),np.eye(2)[[0,1,0,1,1,0,1]]])
        params=dict(G=rng.normal(size=(3,5)),log_beta=np.asarray(3.))
        state=dict(features=np.array([1,1,1,0,0],bool),root=x.mean(0,keepdims=True),den=np.ones((1,5))*.5,
                   omega=np.ones((1,5)),lo=np.zeros((1,5)),span=np.ones((1,5)))
        expected=objective(params,x,[[3,4]],state)
        g=torch.tensor(params['G'],requires_grad=True)
        beta=torch.tensor(params['log_beta'],requires_grad=True)
        anchors=torch.cat((g[:,:3].sigmoid(),g[:,3:].softmax(1)),1)
        actual=concept_step(torch.tensor(x),anchors,torch.tensor(state['root']),torch.tensor(state['den']),
            torch.tensor(state['omega']),beta.exp(),state['features'],lambda v,f:v.clamp_min(f),torch.clamp,lambda v:v.softmax(0))
        for key in ('T','R','F','normalized_cp'):
            np.testing.assert_allclose(expected[key],actual[key].detach(),atol=1e-12,rtol=1e-12)
        prediction=actual['T'].T@anchors[:,3:]
        nll=-(torch.tensor(x[:,3:])*prediction.log()).sum()/len(x)
        loss=prediction_cp_objective(nll,actual['normalized_cp'],.1)
        loss.backward()
        np.testing.assert_allclose(expected['gradients']['G'],g.grad,atol=1e-10,rtol=1e-10)
        np.testing.assert_allclose(expected['gradients']['log_beta'],beta.grad,atol=1e-10,rtol=1e-10)
        self.assertAlmostEqual(expected['loss'],float(loss.detach()),places=12)


