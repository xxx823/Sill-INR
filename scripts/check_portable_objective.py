"""Evaluate both portable loss branches on frozen observations and weights."""
from pathlib import Path
import sys,json,argparse
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from dualfield.host_configuration import load_host_configuration
from dualfield.input_adapter import prepare_observations,validate_prepared_observations
from dualfield.objectives import build_objective_context,masked_objective,compat_objective
from dualfield.model import DualField

def main(case):
 cfg={'synthetic':'Geological_Pilot_P6Fix_K6.json','hobart':'Hobart_Model1_A0G_K11.json'}[case]
 obs={'synthetic':'Geological_Pilot_observations.csv','hobart':'Hobart_Model1_A0G_DATA02_Train_Observations.csv'}[case]
 config=load_host_configuration(ROOT/'data'/case/cfg)
 prepared=prepare_observations(pd.read_csv(ROOT/'data'/case/obs),config)
 audit=validate_prepared_observations(prepared,config,require_unit_supervision=True)
 device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
 context=build_objective_context(prepared,config,device)
 d=context['orientations'].loc[context['orientations'].observation_type.eq('interface')]
 branch=bool(len(context['units'])>0 and len(d)==context['n_contacts'] and context['orientations'].observation_type.eq('interface').all())
 cp=torch.load(ROOT/'checkpoints'/case/'seed_46/checkpoint_epoch_1200.pt',map_location='cpu',weights_only=False)
 model=DualField(cp['q_feature_center'],cp['q_feature_scale']);model.load_state_dict(cp['state_dict'],strict=True);model.to(device).eval()
 loss,terms,iso=(compat_objective(context,model,config['host_unit_count']) if branch else masked_objective(context,model,config))
 levels=[float(iso[config['fields']['host']][x['interface_id']].detach().cpu()) for x in config['interfaces']]
 delta=float(np.max(np.abs(np.asarray(levels)-np.asarray(cp['learned_host_decoder_levels']))))
 loss.backward();g=torch.cat([p.grad.reshape(-1) for p in model.parameters() if p.grad is not None]);assert torch.isfinite(g).all().item()
 print(json.dumps({'case':case,'objective_branch':'p5_compatible' if branch else 'masked_orientation','loss':float(loss.detach().cpu()),'terms':{k:float(v.detach().cpu()) for k,v in terms.items()},'gradient_l2':float(torch.linalg.vector_norm(g).cpu()),'levels_max_abs_error':delta,'audit':audit},indent=2,default=str))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--case',choices=('synthetic','hobart'),required=True);main(p.parse_args().case)
