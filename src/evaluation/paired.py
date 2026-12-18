"""Independent predictions -> pooled metrics, subject-level paired bootstrap, aggregates."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

SEEDS = (17,23,29)
PUBLIC = 'raw full fixed_freq no_space no_coord shared personal_spectrum train_norm precue no_aug gain noise no_eye behavior'.split()
SELF = 'S0 S1 S2 S3 S4 S5 S5G S5N S6 S7'.split()
STRESS = 'S0 S1 S5 S6 S7'.split()
CONTRASTS = {
    'self': 'S1:S0 S2:S1 S3:S2 S4:S1 S5:S3 S5:S4 S5:S1 S5G:S5 S5N:S5 S6:S5 S6:S5G S6:S5N S7:S6 S7:S1 S7:S0 S5:S0 S6:S0',
    'public': 'full:raw full:fixed_freq no_coord:no_space full:no_coord full:no_space personal_spectrum:shared full:personal_spectrum full:shared precue:train_norm full:precue full:train_norm gain:no_aug noise:no_aug full:no_aug full:gain full:noise behavior:no_eye full:behavior full:no_eye'
}

def read_predictions(root,part,model,seed):
    public=part in ('validation','test')
    if public:
        base=root/'runs'
        keys=['subject','session','trial']
        columns=['prob_left','prob_right']
        d=pd.read_csv(base/str(seed)/model/(part+'_predictions.csv')).rename(
            columns={'true_label':'true','pred_label':'pred'})
        ref=pd.read_csv(base/'manifest.csv')
        ref=ref.loc[ref.split==part].set_index(keys).label.sort_index()
        if not d.set_index(keys).true.sort_index().equals(ref):
            raise ValueError('Manifest mismatch')
    else:
        folds=range(1,7) if part!='pressure' else [0]
        keys=['row']
        columns=['p0','p1','p2','p3']
        d=pd.concat([pd.read_csv(root/'predictions'/f'{model}-{part}-{seed}__fold{fold}.csv')
                     for fold in folds],ignore_index=True)
        if not d.label.map({1:0,2:1,7:2,8:3}).equals(d.true):
            raise ValueError('Motor label mismatch')
    n,people={'validation':(600,15),'test':(680,17),'basic':(130,6),
              'enhanced':(130,6),'pressure':(224,7)}[part]
    if len(d)!=n or d.subject.nunique()!=people or d.duplicated(keys).any():
        raise ValueError('Unexpected sample or subject count')
    d=d.sort_values(keys)
    prob=d[columns].to_numpy()
    y=d.true.to_numpy(int)
    p=d.pred.to_numpy(int)
    if not (np.isfinite(prob).all() and prob.min()>=0 and prob.max()<=1
            and np.allclose(prob.sum(1),1,rtol=0,atol=1e-5) and np.array_equal(prob.argmax(1),p)):
        raise ValueError('Nonfinite or inconsistent predictions')
    cm=np.zeros((len(columns),len(columns)),int)
    np.add.at(cm,(y,p),1)
    correct=(p==y)
    result=dict(split=part,model=model,seed=seed,n=n,correct=int(correct.sum()),
                acc=100*correct.mean(),f1=(2*np.diag(cm)/(cm.sum(0)+cm.sum(1))).mean(),
                bacc=100*(np.diag(cm)/cm.sum(1)).mean(),
                ce=-np.log(prob[np.arange(n),y].clip(1e-30)).mean())
    if not public:
        hand,gesture=y//2!=p//2,y%2!=p%2
        result.update(hand_err=hand.sum(),gesture_err=gesture.sum(),
                      samehand_err=(gesture&~hand).sum(),both_err=(gesture&hand).sum())
    return result,d[keys+['true']].to_numpy(),d.subject.to_numpy(),correct.astype(int)

def paired(diff,subjects):
    """Resample entire participants and weight by the number of included trials."""
    unique=np.unique(subjects)
    counts=np.array([(subjects==s).sum() for s in unique])
    effects=np.array([sum(diff.mean(0)[subjects==s]) for s in unique])
    draws=np.random.default_rng(172329).integers(0,len(unique),(5000,len(unique)))
    values=100*effects[draws].sum(1)/counts[draws].sum(1)
    low,high=np.quantile(values,[.025,.975])
    by_seed=100*diff.mean(1)
    return dict(change=by_seed.mean(),low=low,high=high,
                up=int((effects>1e-8).sum()),same=int((abs(effects)<1e-8).sum()),
                down=int((effects< -1e-8).sum()),d17=by_seed[0],d23=by_seed[1],d29=by_seed[2])

def compute(root,part):
    track='public' if part in ('validation','test') else 'self'
    models=PUBLIC if track=='public' else STRESS if part=='pressure' else SELF
    reference=None
    records=[]
    correct={}
    for m in models:
        rows=[]
        for seed in SEEDS:
            record,ix,subject,answers=read_predictions(root,part,m,seed)
            if reference is None:reference=(ix,subject)
            if not np.array_equal(ix,reference[0]) or not np.array_equal(subject,reference[1]):
                raise ValueError('Pairing failed')
            records.append(record)
            rows.append(answers)
        correct[m]=np.stack(rows)
    data=pd.DataFrame(records)
    summary=data.groupby('model',sort=False)[list(data.columns[4:])].agg(['mean','std'])
    summary.columns=['_'.join(index) for index in summary.columns]
    differences=[]
    for item in CONTRASTS[track].split():
        a,b=item.split(':')
        if a in models and b in models:
            differences.append(dict(to=a,ref=b,**paired(correct[a]-correct[b],reference[1])))
    output=root/'report'/'aggregate'
    output.mkdir(parents=True,exist_ok=True)
    for suffix,frame in [('seeds',data),('summary',summary.reset_index()),('paired',pd.DataFrame(differences))]:
        frame.to_csv(output/f'{part}_{suffix}.csv',index=False,float_format='%.9f')
    print(part,len(records),'seed results,',len(differences),'comparisons')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('track',choices=['self','public'])
    parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args()
    for part in (['validation','test'] if args.track=='public' else ['basic','enhanced','pressure']):
        compute(args.root,part)
