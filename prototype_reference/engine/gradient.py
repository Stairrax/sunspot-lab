import numpy as np
from scipy import ndimage as ndi
from model import middle, background, select

def gradient(image, anchor=(50., 50.), *, sigma=1., rough_contrast=.055, slope_min=.012):
    a=middle(image).astype(float)
    if a.shape!=(101,101) or not np.isfinite(a).all():
        return None,'invalid'
    sm=ndi.gaussian_filter(a,sigma)
    bg,noise=background(sm)
    if bg<=0:
        return None,'background'
    rough,status=select(sm<bg-max(rough_contrast*bg,2.5*noise),anchor)
    if status!='ok':
        return None,status
    cy,cx=ndi.center_of_mass(rough*np.maximum(0,1-sm/bg))
    theta=np.arange(180)*np.pi/90
    r=np.arange(0,75,.25)
    yy=cy+np.sin(theta[:,None])*r
    xx=cx+np.cos(theta[:,None])*r
    inside=ndi.map_coordinates(rough.astype(float),[yy,xx],order=1)>.5
    exit_r=r[np.argmax(~inside,axis=1)]
    if np.min(exit_r)<2:
        return None,'center'
    I=ndi.map_coordinates(sm/bg,[yy,xx],order=1,mode='nearest')
    slope=ndi.gaussian_filter1d(I,2,axis=1,order=1)*4
    near=np.abs(r-exit_r[:,None])<=2.5
    j=np.where(near,slope,-np.inf).argmax(axis=1)
    i=np.arange(len(j))
    valid=(slope[i,j]>slope_min)&(j>1)&(j<len(r)-1)
    if valid.mean()<.8:
        return None,'weak'
    j=np.clip(j,1,len(r)-2)
    left,peak,right=slope[i,j-1],slope[i,j],slope[i,j+1]
    sub=np.clip((right-left)/np.maximum(2*(2*peak-left-right),1e-8),-.5,.5)
    radius=np.interp(i,i[valid],(r[j]+.25*sub)[valid],period=len(i))
    radius=ndi.median_filter(radius,5,mode='wrap')
    return (cy,cx,radius),'ok'

def area(contour,w=None):
    cy,cx,r=contour
    if w is None:
        return np.pi*np.mean(r*r)
    y,x=np.indices(w.shape)
    total=0.
    for u in [-.375,-.125,.125,.375]:
        for v in [-.375,-.125,.125,.375]:
            t=np.arctan2(y+u-cy,x+v-cx)*len(r)/(2*np.pi)
            R=np.interp(t,np.arange(len(r)),r,period=len(r))
            total+=w[np.hypot(y+u-cy,x+v-cx)<=R].sum()/16
    return total
