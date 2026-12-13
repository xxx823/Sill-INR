import unittest
import numpy as np
from dualfield.metrics import classification_scores

class MetricsTests(unittest.TestCase):
 def test_fwiou_and_body_on_valid_domain(self):
  truth=np.array([1,1,2,2,0]);pred=np.array([1,2,2,1,2]);
  s=classification_scores(truth,pred,2,truth!=0)
  self.assertAlmostEqual(s["accuracy"],.5)
  self.assertAlmostEqual(s["body_iou"],1/3)
  self.assertAlmostEqual(s["fwiou"],1/3)
 def test_empty_valid_domain_rejected(self):
  with self.assertRaises(ValueError): classification_scores(np.array([0]),np.array([0]),2,np.array([False]))
if __name__=="__main__":unittest.main()
