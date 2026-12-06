import numpy as np
import cv2 
video=cv2.VideoCapture("vtest.py")

patch=np.array([[129, 124, 120, 118, 120],
                  [111, 109, 108, 107, 109],
                  [103, 107, 108, 107, 104],
                  [107, 106, 106, 108, 110],
                  [103, 109, 106, 106, 113]])

kernel = np.array([[-1, 0, 1],
                   [-1, 0, 1],
                   [-1, 0, 1]])

results=[]
for i in range(3):
    for j in range(3):
        results.append((patch[0+i:3+i ,0+j:3+j]*kernel).sum())
print(results)


