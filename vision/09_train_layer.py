import numpy as np
import cv2
from ops import convolution, relu, max_pool,maxpool_backward, relu_backward

import torch
import torch.nn.functional as F


np.random.seed(0)
w = np.random.randn(3, 3) * 0.1
frame=cv2.imread("frame0.png")
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float64) / 255
crop = gray[240:300, 630:690]

vertical = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
target = convolution(crop, vertical)
lr=0.1
target = max_pool(np.maximum(0, convolution(crop, vertical)))
for step in range(1500):
    conv_out = convolution(crop, w)
    r = np.maximum(0, conv_out)
    p = max_pool(r)
    loss = ((p - target) ** 2).mean()
  

    dp = (2 / p.size) * (p - target)
    dr = maxpool_backward(r, dp)
    dconv = relu_backward(conv_out, dr)

    H, W = conv_out.shape
    grad = np.zeros((3, 3))
    for a in range(3):
        for b in range(3):
            grad[a, b] = (dconv * crop[a:a+H, b:b+W]).sum()
    if step == 0:
        wt = torch.tensor(w, requires_grad=True)
        out = F.max_pool2d(F.relu(F.conv2d(torch.tensor(crop)[None, None], wt[None, None])), 2)
        ((out[0, 0] - torch.tensor(target)) ** 2).mean().backward()
        print(np.allclose(wt.grad.numpy(), grad))
    w = w - lr * grad
    if step % 100 == 0:
        print(step, loss)
print(np.round(w, 2))


