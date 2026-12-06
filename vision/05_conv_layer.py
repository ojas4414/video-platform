import numpy as np
import cv2
from ops import convolution, relu, max_pool
maps=[]

kernel = np.array([[-1, 0, 1],
                   [-1, 0, 1],
                   [-1, 0, 1]])
horizontal=kernel.T

frame=cv2.imread("frame0.png")
gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY).astype(np.int32)

maps.append(max_pool(relu(convolution(gray, kernel))))
maps.append(max_pool(relu(convolution(gray, horizontal))))


print(maps[0].shape, maps[1].shape)
print(np.array(maps).shape)
cv2.imwrite("map0.png", np.clip(maps[0], 0, 255).astype(np.uint8))
cv2.imwrite("map1.png", np.clip(maps[1], 0, 255).astype(np.uint8))
