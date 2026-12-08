import numpy as np
import cv2
data=np.load("dataset.npz")
print (data['X'].shape,data['y'][:10])
X=data["X"]
y=data["y"]

row1 = X[y == 1][:8]
row0 = X[y == 0][-8:]
s1=np.hstack(list(row1))
s2=np.hstack(list(row0))
grid=np.vstack([s1,s2])
print(s1.shape, grid.shape)
print(row1.shape, row0.shape)

big=cv2.resize(grid,None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
cv2.imwrite("check.png",big)