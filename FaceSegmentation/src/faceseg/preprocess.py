"""Exact inference letterbox from the locally trained LaPa/Celeb19 parser."""
import numpy as np
from PIL import Image
import torch

MEAN = np.array([.485,.456,.406], dtype=np.float32)
STD = np.array([.229,.224,.225], dtype=np.float32)


def letterbox(image, mask=None, size=480):
    """Resize RGB with preserved aspect ratio; return tensor, mask, (x,y,w,h).

    The image must already be RGB. Optional integer masks use nearest-neighbor
    interpolation and ignore label 255 in padded pixels. This routine retains
    the source model's rounding, padding color and ImageNet normalization.
    """
    w,h = image.size
    scale = size/max(w,h)
    nw,nh = max(1,round(w*scale)),max(1,round(h*scale))
    left,top = (size-nw)//2,(size-nh)//2
    canvas = np.full((size,size,3), 0, dtype=np.uint8)
    canvas[:] = np.round(MEAN*255).astype(np.uint8)
    canvas[top:top+nh,left:left+nw] = np.asarray(image.resize((nw,nh),Image.Resampling.BILINEAR))
    tensor = torch.from_numpy(((canvas.astype(np.float32)/255-MEAN)/STD).transpose(2,0,1).copy())
    target = None
    if mask is not None:
        target = np.full((size,size),255,dtype=np.int64)
        target[top:top+nh,left:left+nw] = np.asarray(mask.resize((nw,nh),Image.Resampling.NEAREST))
        target = torch.from_numpy(target)
    return tensor,target,(left,top,nw,nh)
