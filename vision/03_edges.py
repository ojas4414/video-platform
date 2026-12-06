import numpy as np
import cv2
import time


kernel = np.array([[-1, 0, 1],
                   [-1, 0, 1],
                   [-1, 0, 1]])


def convolution(image,kernel):
    h,w=image.shape
    out=np.zeros((h-2,w-2))
    
    for i in range(h-2):
        for j in range(w-2):
            out[i,j]=(image[0+i:3+i ,0+j:3+j]*kernel).sum()
    return out


frame=cv2.imread("frame0.png")
gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY).astype(np.int32)
out=convolution(gray,kernel)
start = time.time()
out2 = convolution(gray, kernel.T)
print("mine", time.time() - start)
cv2.imwrite("edges_h.png", np.clip(np.abs(out2), 0, 255).astype(np.uint8))
print(out.shape,out.min(),out.max())
print(out)
cv2.imwrite("edges.png", np.clip(np.abs(out), 0, 255).astype(np.uint8))



start1=time.time()
ref = cv2.filter2D(gray.astype(np.float64), -1, kernel.astype(np.float64), borderType=cv2.BORDER_CONSTANT)
print(np.allclose(ref[1:-1, 1:-1], out)) ## this compares if the outpus are identical or not also due to padding we start from 1 in rows and colomns
print("openvc", time.time() - start1)


