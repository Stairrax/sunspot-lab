import numpy as np
from scipy import ndimage as ndi

def middle(a,h=50):
    n=len(a)//2
    return a[n-h:n+h+1,n-h:n+h+1]

def op(a,r,maximum):
    n=len(a)-2*r
    result=np.full((n,n),-np.inf if maximum else np.inf,np.float32)
    combine=np.maximum if maximum else np.minimum
    filt=ndi.maximum_filter1d if maximum else ndi.minimum_filter1d
    prev=-1
    for dy in range(r+1):
        dx=int(np.sqrt(r*r-dy*dy))
        if dx!=prev:
            lines=filt(a,2*dx+1,axis=1)[:,r:-r]
            prev=dx
        combine(result,lines[r+dy:r+dy+n],out=result)
        if dy:
            combine(result,lines[r-dy:r-dy+n],out=result)
    return result

def segment(a,anchor=(50,50)):
    a=a.astype(float)
    y,x=np.mgrid[-50:51,-50:51]
    a/=np.median(middle(a)[np.maximum(abs(x),abs(y))>42])
    sm=ndi.gaussian_filter(a,.7)
    bg,_=background(ndi.gaussian_filter(middle(a),.7))
    closed=op(op(middle(sm,140).astype(np.float32),45,True),45,False)
    mask=(closed-middle(sm))/bg>.16
    seed=ndi.binary_erosion(mask)
    b=ndi.binary_propagation(seed,mask=mask)
    return [select(m,anchor) for m in (threshold_mask(middle(a)),b)]
def select(mask, anchor):
    labels, count = ndi.label(mask)
    choices = []
    for i in range(1, count + 1):
        part = labels == i
        if part.sum() < 5:
            continue
        y, x = np.where(part)
        distance = np.min((y - anchor[0]) ** 2 + (x - anchor[1]) ** 2) ** 0.5
        choices.append((distance, i))
    choices.sort()
    if not choices or choices[0][0] > 5:
        return np.zeros_like(mask), "not_found"
    if len(choices) > 1 and choices[1][0] - choices[0][0] < 1:
        return np.zeros_like(mask), "ambiguous"
    part = labels == choices[0][1]
    if part[0].any() or part[-1].any() or part[:, 0].any() or part[:, -1].any():
        return part, "clipped"
    return part, "ok"


def background(a):
    y, x = np.indices(a.shape)
    edge = np.minimum.reduce([y, x, a.shape[0] - 1 - y, a.shape[1] - 1 - x]) < 6
    b = a[edge]
    med = np.median(b)
    return med, 1.4826 * np.median(np.abs(b - med))


def threshold_mask(a, sigma=0.7, contrast=0.12, k=3):
    sm = ndi.gaussian_filter(a, sigma)
    bg, noise = background(sm)
    return sm < bg - max(contrast * bg, k * noise)
