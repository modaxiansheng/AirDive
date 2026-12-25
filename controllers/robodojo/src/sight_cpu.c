// AirDive isolated CPU prototype. Derived from the numerical definitions of
// PyRUA-Lean robodojo_sight.py (Copyright 2026 PyRUA-Lean Contributors).
// Apache License, Version 2.0. See LICENSE.pyrualean and NOTICE.pyrualean.
// Modifications: fuse scalar grid lookups, stop marching at the first hit on each ray,
// execute shadow coverage and bilinear mask reads in bounded-memory loops.
#include <math.h>
#include <stddef.h>
#include <stdint.h>

static inline int index_xy(double x, double y, const double *lo, double cell, int nx, int ny) {
    double i=nearbyint((x-lo[0])/cell), j=nearbyint((y-lo[1])/cell);
    if (!(i >= 0 && i < nx && j >= 0 && j < ny)) return -1;
    return (int)j*nx+(int)i;
}

void ray_hits(int pixels, int ns, int nx, int ny, double base, double cell,
              const double *lo, const double *low, const double *high,
              const double *pos, const double *rays, const double *t0, const double *t1,
              const double *samples, double *out) {
    const double slack=cell*0.5;
    for(int k=0;k<pixels;++k) {
        if(!(t1[k]>=t0[k])) continue;
        const double *d=rays+3*k;
        for(int s=0;s<ns;++s) {
            const double t=t0[k]+(t1[k]-t0[k])*samples[s];
            const double x=pos[0]+d[0]*t, y=pos[1]+d[1]*t;
            int index=index_xy(x,y,lo,cell,nx,ny);
            if (index<0) continue;
            const double z=pos[2]+d[2]*t-base;
            if(z>=low[index]-slack && z<=high[index]+slack) {
                out[k]=t;
                break;
            }
        }
    }
}

int shadow_coverage(int pixels,int ns,int nx,int ny,double cell,const double *lo,
                    const uint8_t *cells,const double *foot,const double *shadow,const double *samples) {
    int total=0;
    for(int k=0;k<pixels;++k) {
        const double dx=shadow[k*2]-foot[0],dy=shadow[k*2+1]-foot[1];
        for(int j=0;j<ns;++j) {
            int index=index_xy(foot[0]+dx*samples[j],foot[1]+dy*samples[j],lo,cell,nx,ny);
            if(index>=0 && cells[index]) {++total;break;}
        }
    }
    return total;
}

void sample_mask(int n,int h,int w,double outside,const float *field,
                 const double *row,const double *col,const double *depth,double *out) {
    for(int i=0;i<n;++i){
        double r=row[i],c=col[i];
        if(!(depth[i]>1.e-6 && r>=0. && r<=h-1 && c>=0. && c<=w-1)){out[i]=outside;continue;}
        int ir=(int)r, ic=(int)c;
        if(ir>h-2)ir=h-2;
        if(ic>w-2)ic=w-2;
        const float *p=field+ir*w+ic;
        double fr=r-ir,fc=c-ic;
        out[i]=p[0]*(1.-fr)*(1.-fc)+p[w]*fr*(1.-fc)+p[1]*(1.-fr)*fc+p[w+1]*fr*fc;
    }
}
