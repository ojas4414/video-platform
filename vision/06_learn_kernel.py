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
for step in range(1000):
    prediction = convolution(crop, w)
    loss = ((prediction - target) ** 2).mean()
    print(loss)
    grad=np.zeros((3,3))
    H,W =prediction.shape
    N=prediction.size
    for a in range(3):
        for b in range(3):
            grad[a, b] = (2 / prediction.size) * ((prediction - target) * crop[a:a+H, b:b+W]).sum()
    w=w-grad*lr
    if step%100==0:
        print(step,loss)

print(np.round(w, 2))

print(grad)
eps = 1e-5
w_up = w.copy()
w_up[0, 0] += eps
w_down = w.copy()
w_down[0, 0] -= eps
loss_up = ((convolution(crop, w_up) - target) ** 2).mean()
loss_down = ((convolution(crop, w_down) - target) ** 2).mean()
print((loss_up - loss_down) / (2 * eps))