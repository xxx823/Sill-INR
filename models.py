"""Frozen A0-G P6-Fix inference from a trusted local checkpoint (no training)."""
import numpy as np
import torch
import torch.nn.functional as F

def predict(checkpoint, xyz, lower, upper):
    xyz=np.asarray(xyz,dtype=np.float32);lo=np.asarray(lower,dtype=np.float32);hi=np.asarray(upper,dtype=np.float32)
    if xyz.ndim!=2 or xyz.shape[1]!=3 or lo.shape!=(3,) or np.any(hi<=lo): raise ValueError("invalid coordinates or bounds")
    u=torch.from_numpy(2*(xyz-lo)/(hi-lo)-1);inp=torch.cat((u,torch.zeros_like(u)),dim=1)
    state=checkpoint['state_dict'];outputs=[]
    with torch.no_grad():
        for f in range(2):
            x=inp
            for layer in range(4):
                stem=f'series_heads.{f}.net.{layer}.linear.'
                x=F.linear(x,state[stem+'weight'],state[stem+'bias'])
                if layer<3:x=F.softplus(x,beta=30.0)
            outputs.append(x[:,0].cpu().numpy())
    return np.stack(outputs,axis=1)

def decode(fields,body_level,host_levels):
    levels=np.asarray(host_levels); values=np.asarray(fields)
    if values.ndim!=2 or values.shape[1]!=2 or not np.all(np.diff(levels)>0):raise ValueError('invalid fields or host levels')
    result=np.digitize(values[:,1],levels).astype(np.int16)+1
    result[values[:,0]<=float(body_level)]=len(levels)+2
    return result
