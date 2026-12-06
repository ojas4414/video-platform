import cv2
video= cv2.VideoCapture("vtest.avi")
ok,frame =video.read()
cv2.imwrite("frame0.png",frame)
gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
print(frame.shape, gray.shape)
print(gray.dtype, gray.min(), gray.max())
print(gray[100:105, 200:205])
gray[100:150, 200:250] = 255
cv2.imwrite("edited.png", gray)