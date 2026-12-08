import numpy as np,torch 
import torch.nn as nn
data=np.load("split.npz")
xt=torch.tensor(data["Xtr"]).permute(0, 3, 1, 2).float() / 255
xte=torch.tensor(data["Xte"]).permute(0, 3, 1, 2).float() / 255
yt=torch.tensor(data["ytr"]).long()
yte=torch.tensor(data["yte"]).long()
print(xt.shape, yt.shape, xte.shape)
model=nn.Sequential(
    nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), nn.Linear(1024, 2),
)
print(model(xt[:4]).shape)
print(sum(p.numel() for p in model.parameters()))
