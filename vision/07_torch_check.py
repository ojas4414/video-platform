import torch 
import torch.nn.functional as F
import numpy as np
import cv2
from ops import convolution, relu, max_pool

np.random.seed(0)
w = np.random.randn(3, 3) * 0.1
frame=cv2.imread("frame0.png")
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float64) / 255
crop = gray[240:300, 630:690]

vertical = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
target = convolution(crop, vertical)
lr=0.1

x=torch.tensor(crop)[None,None]
wt = torch.tensor(w, requires_grad=True)
t = torch.tensor(target)[None, None]
pred = F.conv2d(x, wt[None, None])
loss_t = ((pred - t) ** 2).mean()
loss_t.backward()
prediction = convolution(crop, w)
H, W = prediction.shape
grad = np.zeros((3, 3))
for a in range(3):
        for b in range(3):
            grad[a, b] = (2 / prediction.size) * ((prediction - target) * crop[a:a+H, b:b+W]).sum()
print(np.allclose(wt.grad.numpy(), grad))