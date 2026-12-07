import numpy as np
from ops import maxpool_backward, relu_backward
import torch
import torch.nn.functional as F


x = np.array([[3, -2, 5, -1], [-4, 7, 0, 2], [1, -3, -6, 8], [9, 4, -2, -5]])
r = np.maximum(0, x)
dp = np.array([[1, 2], [3, 4]])
dr = maxpool_backward(r, dp)
print(dr)
print(relu_backward(x, dr))



xt = torch.tensor(x, dtype=torch.float64)[None, None].requires_grad_()
p = F.max_pool2d(F.relu(xt), 2)
p.backward(torch.tensor(dp, dtype=torch.float64)[None, None])
print(np.allclose(xt.grad[0, 0].numpy(), relu_backward(x, dr)))