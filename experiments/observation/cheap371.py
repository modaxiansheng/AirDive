"""Low-cost image tests, independent of the controller's proposals."""
import numpy as np
def edges(rgb):
    rgb=rgb.astype(np.int16)
    edge=np.zeros(rgb.shape[:2],bool)
    x=np.max(np.abs(np.diff(rgb,axis=1)),axis=-1)>=24
    y=np.max(np.abs(np.diff(rgb,axis=0)),axis=-1)>=24
    edge[:,:-1]|=x;edge[:,1:]|=x;edge[:-1,:]|=y;edge[1:,:]|=y
    return edge
def cheap(mode,primary,second,diag):
    assert mode in ('area','edge')
    region=primary.depth==0
    if mode=='edge':region&=edges(primary.rgb)
    total=int(region.sum())
    valid=int(np.count_nonzero(region&(second.depth>0)&np.isfinite(second.depth)))
    diag[mode+'_total']=total;diag[mode+'_valid']=valid
    return 'add' if total and 4*valid<3*total else 'refit'
