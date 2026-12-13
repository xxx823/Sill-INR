import unittest
from dualfield import objectives

class TrainingCoreTest(unittest.TestCase):
    def test_model_architecture_and_gradients(self):
        import torch
        from dualfield.model import DualField
        model = DualField()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 267266)
        fields, coords = model(torch.zeros((3, 3)))
        self.assertEqual(tuple(fields.shape), (3, 2))
        self.assertTrue(torch.autograd.grad(fields.sum(), coords)[0].isfinite().all())

    def test_seed_46_matches_frozen_initialisation(self):
        import hashlib, torch
        from dualfield.model import DualField
        torch.manual_seed(46)
        model = DualField()
        h=hashlib.sha256()
        for name, value in sorted(model.series_heads.state_dict().items()):
            h.update(name.encode("utf8")); h.update(value.detach().cpu().contiguous().numpy().tobytes())
        self.assertEqual(h.hexdigest(), "e0bcb552864be88ff3ef1aecc2eca32b1caef2cbb91a827e7c185d950f482341")

    def test_both_objective_branches_are_available(self):
        self.assertTrue(callable(objectives.build_objective_context))
        self.assertTrue(callable(objectives.masked_objective))
        self.assertTrue(callable(objectives.compat_objective))

if __name__ == "__main__": unittest.main()
