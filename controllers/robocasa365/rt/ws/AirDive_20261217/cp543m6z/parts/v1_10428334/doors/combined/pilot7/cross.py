"""Independent vertical bands of a partially visible articulated face."""
import numpy as np
def sheet(x,u,z,plane,low,high,mode):
    visible=(z>=low)&(z<high)&(u>-.064)&(u<.538)&(x>plane-.228)&(x<plane+.013)
    x=x[visible];u=u[visible];z=z[visible]
    if not 96<=len(x)<=5000:return
    # Two anchors 20 cm apart. Equal horizontal bins prevent a nearby
    # occluder from winning simply by returning many pixels in one column.
    bins=np.clip(np.floor((u+.065)/.03).astype(int),0,20)
    costs=1/np.maximum(np.bincount(bins)[bins],8.)
    modes=[]
    for k in np.linspace(.17,.437,55):
        centers=(plane-x+k*u)/k
        cell=np.rint((centers-.31)*k/.002).astype(int)
        useful=(centers>.321)&(centers<.524)
        if useful.sum()<86:continue
        hist=np.bincount(cell[useful],weights=costs[useful])
        value=hist+np.r_[0.,hist[:-1]]+np.r_[hist[1:],0.]
        best=np.argmax(value)
        modes.append((float(value[best]),k,plane-k*.31-best*.002))
    if not modes:return
    fits=[]
    for votes,k,b in sorted(modes,reverse=True)[:10]:
        for tol in (.004,.002,.001):
            ok=np.abs(x-k*u-b)<tol
            if ok.sum()<80 or np.ptp(u[ok])<.22:break
            k,b=np.polyfit(u[ok],x[ok],1)
        else:
            if not .17<k<.437:continue
            radius=(plane-b)/k
            if not .324<radius<.523:continue
            keep=np.abs(x-k*u-b)<.001
            v=u[keep];n=len(v)
            if n<80:continue
            width=float(np.ptp(v))
            a,d=np.quantile(v,[.02,.98])
            residual=float(np.std(x[keep]-k*v-b))
            if residual>.0006 or d-a<.215 or np.ptp(z[keep])<.012:continue
            if mode=='sill':
                if n<90 or a>.018 or d<radius-.037 or width<.34:continue
                if (v<.054).sum()<10 or (v>radius-.045).sum()<10:continue
            elif mode=='inset':
                if n<220 or n<.26*len(u) or a>.095 or d<radius-.093 or width<.248:continue
                if (v<.12).sum()<24 or (v>radius-.14).sum()<24:continue
            else:raise ValueError(mode)
            item=(float(k),float(b),float(radius),residual,int(n),float(a),float(d),float(costs[keep].sum()))
            if not any(abs(radius-x[2])<.004 and abs(k-x[0])<.004 for x in fits):fits.append(item)
    if not fits:return
    fits.sort(key=lambda f:-f[-1])
    k,b,r,_,_,_,_,score=fits[0]
    if any(t[-1]>score*.87 and (abs(t[0]-k)>.009 or abs(t[2]-r)>.012)for t in fits[1:]):return
    return fits[0]

def repeat(x,u,z,report,h,side):
    if side>0:return
    bounds=None
    if 'opposite_sill'in report:
        mode='inset'
        bounds=((1.58,1.638),(1.648,1.718))
    elif len(report.get('edges',[]))==1 and report['edges'][0]['sign']==side:
        mode='sill'
        bounds=((1.395,1.418),(1.422,1.453))
    if bounds is None:return
    plane=report['plane']
    rows=[sheet(x,u,z,plane,lo,hi,mode)for lo,hi in bounds]
    if not all(rows):return
    a,b=rows
    if abs(a[0]-b[0])>.006 or abs(a[2]-b[2])>.006:return
    k,c=np.mean(np.array(rows)[:,:2],axis=0)
    r=(plane-c)/k;angle=np.arctan(k)
    if mode=='inset':
        if abs(report['opposite_sill']-r)>.009:return
    else:
        edge=report['edges'][0]
        near=r*(1-np.cos(angle))-abs(edge['edge_y']-h['y'])*np.cos(angle)
        if max(abs(row[5]-near)for row in rows)>.025:return
    return dict(radius=float(r),angle=float(angle),pixels=int(a[4]+b[4]),residual=max(a[3],b[3]),cross_mode=mode,cross_bands=rows)


"""Check the second door against independently measured first-leaf span."""
import numpy as np
def inset_cross(x,u,z,plane,radius,debug=None):
    if not .324<radius<.523:return
    layers=[]
    for lo,hi in ((1.58,1.638),(1.648,1.718)):
        # Fit the moving face from two physically distinct rows. The other
        # leaf fixes an approximate pivot, never the final fitted radius.
        m=(u>.03)&(u<radius-.036)&(z>lo)&(z<hi)&(x>plane-.204)&(x<plane-.003)
        X=x[m];Y=u[m];Z=z[m]
        if not 200<=len(X)<=5000:return
        k=(plane-X)/(radius-Y)
        hist,edges=np.histogram(k,bins=np.arange(.168,.438,.002))
        kernel=np.convolve(hist,np.ones(7),mode='valid')
        j=int(np.argmax(kernel));slope=float(edges[j]+.007)
        intercept=plane-radius*slope
        for tol in (.005,.0025,.0014):
            good=np.abs(X-slope*Y-intercept)<tol
            if good.sum()<90 or np.ptp(Y[good])<.15:return
            slope,intercept=np.polyfit(Y[good],X[good],1)
        if not .17<slope<.437:return
        keep=np.abs(X-slope*Y-intercept)<.001
        V=Y[keep]
        if len(V)<100:return
        eq=(plane-intercept)/slope
        std=np.std(X[keep]-slope*V-intercept)
        support=[int(((V>=cut)&(V<cut+.03)).sum())for cut in np.arange(.03,radius-.036,.03)]
        a,b=np.quantile(V,[.02,.98])
        sig=[float(slope),float(intercept),float(eq),float(std),int(keep.sum()),float(a),float(b),float(np.ptp(Z[keep]))]
        if debug is not None:debug.append([len(X),int(kernel[j]),support,sig])
        if not (.324<eq<.523 and abs(eq-radius)<.009 and std<.00061):return
        if len(V)<180 or len(V)<.35*len(X) or b-a<.211 or np.ptp(Z[keep])<.025:return
        if sum(s>=8 for s in support)<8:return
        if a>.115 or b<radius-.116:return
        layers.append(sig)
    a,b=layers
    if abs(a[0]-b[0])>.006 or abs(a[2]-b[2])>.006:return
    k,t=np.mean(np.array(layers)[:,:2],axis=0)
    return dict(angle=float(np.arctan(k)),radius=float((plane-t)/k),pixels=int(a[4]+b[4]),residual=max(a[3],b[3]),paired_inset=layers)

