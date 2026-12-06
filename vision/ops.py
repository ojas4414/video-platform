import numpy as np
import cv2



def convolution(image,kernel):
    h,w=image.shape
    out=np.zeros((h-2,w-2))
    
    for i in range(h-2):
        for j in range(w-2):
            out[i,j]=(image[0+i:3+i ,0+j:3+j]*kernel).sum()
    return out


def relu(x):
    for i in range(len(x)):
        for j in range(len(x[0])):
            x[i][j]=max(0,x[i][j])
    return x
def max_pool(x):
    h,w=x.shape
    max_p=np.zeros((h//2, w//2))
    for i in range(h//2):
        for j in range(w//2):
            max_p[i,j]=x[2*i:2*i+2, 2*j:2*j+2].max()
    return max_p


