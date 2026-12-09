import numpy as np, torch
import torch.nn as nn
data=np.load("split.npz")
xt=torch.tensor(data["Xtr"]).permute(0, 3, 1, 2).float() / 255
xte=torch.tensor(data["Xte"]).permute(0, 3, 1, 2).float() / 255
yt=torch.tensor(data["ytr"]).long()
yte=torch.tensor(data["yte"]).long()
print(xt.shape, yt.shape, xte.shape)

def run(seed, lr):
    torch.manual_seed(seed)
    model=nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(1024, 2),
    )
    loss_fn=nn.CrossEntropyLoss()
    optimizer=torch.optim.Adam(model.parameters(), lr=lr)
    for e in range(20):
        scores=model(xt)
        loss=loss_fn(scores, yt)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    pred=model(xte).argmax(1)
    return (pred==yte).float().mean().item()

for lr in [0.01, 0.001]:
    accs = [run(s, lr) for s in range(5)] 
    print(lr, accs, sum(accs)/len(accs))