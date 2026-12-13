"""Query a trusted local P6-Fix checkpoint; no training or project imports."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from models import predict, decode

def main():
 p=argparse.ArgumentParser();p.add_argument('--case',choices=['synthetic','hobart'],required=True);p.add_argument('--seed',type=int,choices=[11,23,46],default=46);p.add_argument('--xyz',nargs=3,type=float,required=True);args=p.parse_args()
 cfgfile={'synthetic':'Geological_Pilot_P6Fix_K6.json','hobart':'Hobart_Model1_A0G_K11.json'}[args.case]
 cfg=json.loads((ROOT/'data'/args.case/cfgfile).read_text(encoding='utf-8'));bounds=np.asarray(cfg['input']['coordinate_bounds'],dtype=np.float32)
 ck=ROOT/'checkpoints'/args.case/f'seed_{args.seed}'/'checkpoint_epoch_1200.pt'
 payload=torch.load(ck,map_location='cpu',weights_only=False)
 values=predict(payload,np.asarray([args.xyz]),bounds[:,0],bounds[:,1]);units=decode(values,payload['body_contact_level'],payload['learned_host_decoder_levels'])
 print(json.dumps({'case':args.case,'seed':args.seed,'xyz':args.xyz,'body_field':float(values[0,0]),'host_field':float(values[0,1]),'body_level':payload['body_contact_level'],'host_levels':payload['learned_host_decoder_levels'],'unit_id':int(units[0])},indent=2))
if __name__=='__main__':main()
