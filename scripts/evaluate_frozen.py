"""Evaluate frozen classification arrays on the valid reference domain."""
from pathlib import Path
import argparse,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from dualfield.metrics import classification_scores

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',choices=['synthetic','hobart'],required=True);p.add_argument('--reference',type=Path,required=True);p.add_argument('--prediction',type=Path,required=True);a=p.parse_args()
 refkey={'synthetic':'joint_lithology','hobart':'joint_unit_id_body_12_host_1_to_11_aboveground_0'}[a.case]
 predkey={'synthetic':'joint_class','hobart':'joint_unit_id_body_12_host_1_to_11'}[a.case]
 body={'synthetic':7,'hobart':12}[a.case]
 with np.load(a.reference) as z:ref=z[refkey].copy()
 with np.load(a.prediction) as z:pred=z[predkey].copy()
 print(json.dumps({'case':a.case,'valid_nodes':int((ref>0).sum()),**classification_scores(ref,pred,body,ref>0)},indent=2))
if __name__=='__main__':main()
