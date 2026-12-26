import hashlib
import struct
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
RAW = ROOT.parent / 'MNIST_Project(1)' / 'MNIST_Project' / 'data' / 'MNIST' / 'raw'
MEAN, STD = 0.1307, 0.3081


def read_idx(path):
    with open(path, 'rb') as f:
        _, kind, ndim = struct.unpack('>HBB', f.read(4))
        if kind != 8:
            raise ValueError('Expected uint8 IDX')
        shape = struct.unpack('>' + 'I'*ndim, f.read(4*ndim))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(shape).copy()


def load(train=True, device='cpu'):
    prefix = 'train' if train else 't10k'
    x = torch.from_numpy(read_idx(RAW / f'{prefix}-images-idx3-ubyte')).unsqueeze(1)
    y = torch.from_numpy(read_idx(RAW / f'{prefix}-labels-idx1-ubyte')).long()
    return x.to(device), y.to(device)


def split():
    # Identical to original random_split(..., generator=manual_seed(42)).
    idx = torch.randperm(60000, generator=torch.Generator().manual_seed(42))
    return idx[:50000], idx[50000:]


def canonicalize(x):
    """Infer background polarity from the border; return bright strokes."""
    edge = torch.cat([x[:,:,0,:], x[:,:,-1,:], x[:,:,1:-1,0], x[:,:,1:-1,-1]], -1)
    return torch.where((edge.mean((1,2)) > .5)[:,None,None,None], 1-x, x)


def prepare(x, invert=False, canonical=False):
    x = x.float()/255
    if invert:
        x = 1-x
    if canonical:
        x = canonicalize(x)
    return (x-MEAN)/STD


def augment(x, level='none', mixed=False):
    x = x.float()/255
    if level != 'none':
        n = len(x)
        strength = 1 if level == 'light' else 1.5
        angle = (torch.rand(n, device=x.device)*2-1)*(.1745*strength)
        theta = torch.zeros(n,2,3,device=x.device)
        scale = 1+(torch.rand(n,device=x.device)*2-1)*.08*strength
        theta[:,0,0] = angle.cos()*scale
        theta[:,1,1] = angle.cos()*scale
        theta[:,0,1] = -angle.sin()*scale
        theta[:,1,0] = angle.sin()*scale
        theta[:,:,2] = (torch.rand(n,2,device=x.device)*2-1)*.15*strength
        x = F.grid_sample(x, F.affine_grid(theta,x.shape,align_corners=False),
                          align_corners=False)
    if mixed:
        mask = torch.rand(len(x),1,1,1,device=x.device)<.5
        x = torch.where(mask, 1-x, x)
    return (x-MEAN)/STD


def audit(out):
    a,b = split()
    assert len(set(a.tolist()) & set(b.tolist())) == 0
    x,y = load(False)
    assert x.shape == (10000,1,28,28) and y.min()==0 and y.max()==9
    assert torch.equal(x.to(torch.int16)+(255-x).to(torch.int16), torch.full_like(x,255,dtype=torch.int16))
    assert torch.allclose(prepare(x,canonical=True),prepare(x,True,True),atol=1e-6)
    np.savez(out/'split_seed42.npz',train=a.numpy(),validation=b.numpy())
    return {'train':50000,'validation':10000,'test':10000,'inverted_test':10000,
        'split_seed':42,'validation_sha256':hashlib.sha256(b.numpy().tobytes()).hexdigest(),
        'raw_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in RAW.iterdir() if p.suffix!='.gz'},
        'checks':'split disjoint, IDX shape, labels, inversion, polarity equivalence passed'}
