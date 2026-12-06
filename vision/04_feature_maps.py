import numpy as np 

x = np.array([[3, -2, 5, -1],
              [-4, 7, 0, 2],
              [1, -3, -6, 8],
              [9, 4, -2, -5]])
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

print(relu(x))
print(max_pool(relu(x)))