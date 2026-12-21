# this code is from Kent
import torch, numpy as np, scipy.stats as st, json
from sklearn.metrics import roc_auc_score
P='saved_predictions/'
C=("No Finding","Atelectasis","Cardiomegaly","Effusion","Infiltration","Mass","Nodule","Pneumonia","Pneumothorax","Consolidation","Edema","Emphysema","Fibrosis","Pleural_Thickening","Hernia")
M=["v1_simple_cnn","v2_larger_cnn","v4_resnet50_cnn","v5_vision_transformer"]
y=torch.load(P+'target.pt').float().numpy()
pr={m:torch.load(P+m+'.pt').float().numpy() for m in M}
print('test shape',y.shape,{m:pr[m].shape for m in M})
print('prevalence',dict(zip(C,(y.mean(0)*100).round(2))), 'counts',dict(zip(C,y.sum(0).astype(int))))
# fast DeLong
def midrank(x):
    J=np.argsort(x);Z=x[J];N=len(x);T=np.zeros(N);i=0
    while i<N:
        j=i
        while j<N and Z[j]==Z[i]: j+=1
        T[i:j]=0.5*(i+j-1)+1;i=j
    T2=np.empty(N);T2[J]=T;return T2
def delong(preds,label):
    pos=label==1; m=pos.sum(); n=(~pos).sum()
    k=len(preds); X=[p[pos] for p in preds]; Y=[p[~pos] for p in preds]
    tx=np.array([midrank(a) for a in X]); ty=np.array([midrank(a) for a in Y]); tz=np.array([midrank(p[np.r_[np.where(pos)[0],np.where(~pos)[0]]]) for p in preds])
    aucs=tz[:,:m].sum(1)/m/n-(m+1)/2/n
    v01=(tz[:,:m]-tx)/n; v10=1-(tz[:,m:]-ty)/m
    S=np.atleast_2d(np.cov(v01))/m+np.atleast_2d(np.cov(v10))/n
    return aucs,S
out={}
for i,c in enumerate(C):
    preds=[pr[m][:,i].astype(np.float64) for m in M]
    aucs,S=delong(preds,y[:,i])
    se=np.sqrt(np.diag(S))
    row={}
    for k,m in enumerate(M):
        z=(aucs[k]-0.5)/se[k]; row[m]=dict(auc=aucs[k],lo=aucs[k]-1.96*se[k],hi=aucs[k]+1.96*se[k],p_vs_chance=2*st.norm.sf(abs(z)))
    # resnet vs others
    r=2
    for k in [0,1,3]:
        d=aucs[r]-aucs[k]; v=S[r,r]+S[k,k]-2*S[r,k]; row[f'resnet_minus_{M[k]}']=dict(d=d,p=2*st.norm.sf(abs(d)/np.sqrt(v)))
    d=aucs[0]-aucs[1]; v=S[0,0]+S[1,1]-2*S[0,1]; row['simple_minus_deep']=dict(d=d,p=2*st.norm.sf(abs(d)/np.sqrt(v)))
    out[c]=row
for c in C:
    r=out[c]; print(f"{c:20s}", ' '.join(f"{r[m]['auc']:.3f}[{r[m]['lo']:.3f},{r[m]['hi']:.3f}]p{r[m]['p_vs_chance']:.1e}" for m in M))
    print(' '*20, {k:(round(v['d'],4),f"{v['p']:.1e}") for k,v in r.items() if 'minus' in k})
# mean AUC over 8 and 14 with bootstrap CI (image-level), paired diff resnet-simple
rng=np.random.default_rng(0); N=len(y); B=200
idx8=[1,2,3,4,5,6,7,8]
def mean_auc(ix,cols,m): return np.mean([roc_auc_score(y[ix,j],pr[m][ix,j]) for j in cols])
for cols,name in [(idx8,'8'),(list(range(1,15)),'14')]:
    pt={m:mean_auc(np.arange(N),cols,m) for m in M}
    bs={m:[] for m in M}
    for b in range(B):
        ix=rng.integers(0,N,N)
        for m in M: bs[m].append(mean_auc(ix,cols,m))
    for m in M: print(name,m,round(pt[m],4),np.percentile(bs[m],[2.5,97.5]).round(4))
    d=np.array(bs['v4_resnet50_cnn'])-np.array(bs['v1_simple_cnn']); print(name,'resnet-simple diff CI',np.percentile(d,[2.5,97.5]).round(4),'frac<=0',(d<=0).mean())
json.dump(out,open('results/delong.json','w'),indent=1,default=float)
# logit stats for ViT
v=pr['v5_vision_transformer']; print('ViT logits std per class',v.std(0).round(4), 'mean',v.mean(0).round(3))
print('ResNet logit mean',pr['v4_resnet50_cnn'].mean(0).round(2))
