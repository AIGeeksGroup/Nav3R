"""Exact accelerated equivalent of the NumPy perspective splat loop."""
import os,sys,warnings
import numpy as np
# Reuse the user's already installed CPython-3.12 Numba runtime; no installation.
sys.path.append('C:/Users/12844/miniconda3/Lib/site-packages')
with warnings.catch_warnings():
 warnings.filterwarnings('ignore',message='A NumPy version.*required for this version of SciPy.*')
 from numba import njit,prange,set_num_threads
set_num_threads(min(8,os.cpu_count() or 1))

@njit(cache=False)
def nearest(depth,rad,rr,y,x):
 h,w=depth.shape;best=np.inf;by=-1;bx=-1
 # Same offset order and strict depth comparison as the original implementation.
 for dy in range(-rr,rr+1):
  sy=y-dy
  if sy<0 or sy>=h:continue
  for dx in range(-rr,rr+1):
   sx=x-dx
   if sx<0 or sx>=w:continue
   src=depth[sy,sx]
   if src<best and dx*dx+dy*dy<=rad[sy,sx]*rad[sy,sx]:best=src;by=sy;bx=sx
 return by,bx

@njit(parallel=True,cache=False)
def kernel(depth,base,rad,rr,bg):
 h,w=depth.shape;out=np.empty((h,w,3),np.uint8);mask=np.zeros((h,w),np.uint8)
 for y in prange(h):
  for x in range(w):
   by,bx=nearest(depth,rad,rr,y,x)
   if by>=0:
    mask[y,x]=1
    for c in range(3):out[y,x,c]=base[by,bx,c]
   else:
    for c in range(3):out[y,x,c]=bg[c]
 return out,mask

def raster(depth,base,rad,rr,bg):
 out,mask=kernel(depth,base,rad,rr,bg)
 return out,float(mask.mean())
