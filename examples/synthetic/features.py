"""Illustrate Figs. 5, 7 and 8. The default uses generated waves and untrained weights."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.signal import welch
from src.models.cnn_transformer import Decoder
from src.preprocessing.self_collected import preprocess

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--private-run',type=Path,help='Optional authorized self-collected run')
    args=p.parse_args()
    from src.training.cli import outside
    output=outside(args.output)
    output.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(17)
    model=Decoder('S1').eval()
    t=np.arange(750)/250
    if args.private_run:
        base=args.private_run
        ckpt=torch.load(base/'weights/S1-enhanced-17__fold1.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(ckpt['state_dict'])
        with np.load(base/'windows.npz',allow_pickle=False) as data:
            x=data['x'][:130].astype(float)
        mu,sd=ckpt['mean'].numpy(),ckpt['std'].numpy()
        title='Private trial • local only'
    else:
        rng=np.random.default_rng(17)
        x=3*rng.normal(size=(8,32,750))+np.sin(2*np.pi*10*t)[None,None,:]*6
        x[0,0,85:100]+=100
        z=preprocess(x,'enhanced')
        mu,sd=z[1:].mean((0,2),keepdims=True),z[1:].std((0,2),keepdims=True)
        title='Synthetic illustration • untrained model'
    a,b=[preprocess(x,k) for k in ('basic','enhanced')]
    inp=torch.tensor((b[:1]-mu)/sd,dtype=torch.float32)
    with torch.inference_mode():
        features=model.conv(inp)[0].numpy()
    fig,ax=plt.subplots(2,2,figsize=(10,6),layout='constrained')
    for j in range(3):
        ax[0,0].plot(t,inp[0,j].numpy()+6*j,lw=.7)
    ax[0,0].set(title='Example standardized traces',xlabel='Time (s)')
    for sig,name in [(a,'Band-pass'),(b,'Robust')]:
        ax[0,1].plot(t,sig[0,0],label=name,lw=.8)
        f,w=welch(sig,250,nperseg=250,noverlap=125,axis=-1)
        ax[1,0].semilogy(f[:41],np.median(w,axis=(0,1))[:41],label=name)
    ax[0,1].set(title='First electrode',xlabel='Time (s)',ylabel='Amplitude (microvolts)')
    ax[0,1].legend()
    ax[1,0].set(title='Median power spectral density',xlabel='Frequency (Hz)')
    ax[1,1].imshow(features,aspect='auto',cmap='viridis')
    ax[1,1].set(title='After convolution',xlabel='Time token',ylabel='Feature channel')
    fig.suptitle(title)
    fig.savefig(output/'feature_example.png',dpi=240)
    plt.close(fig)

if __name__=='__main__':main()
