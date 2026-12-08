import numpy as np

data=np.load("dataset.npz")


X=data["X"]
y=data["y"]
fr=data["F"]
cut=np.percentile(fr,80)
train= fr<=cut
print(cut,train.sum(),(~train).sum())


xt,yt=X[train],y[train]
xte,yte=X[~train],y[~train]
print(len(yt),yt.sum(),len(yte),yte.sum())
np.savez("split.npz", Xtr=xt, ytr=yt, Xte=xte, yte=yte)