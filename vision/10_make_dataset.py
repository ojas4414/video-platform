import sqlite3
import cv2
import numpy as np
db=sqlite3.connect("events.db")
rows=db.execute(
    "SELECT name, frame_no, x1, y1, x2, y2 FROM detections"
)

video=cv2.VideoCapture("vtest.avi")
x=[]
y=[]
boxes={}
rows_dict=(dict(r) for r in rows)
for row in rows:
    
    name,  frame_no, x1, y1, x2, y2=row
    video.set(cv2.CAP_PROP_POS_FRAMES,frame_no)
    ok,frame=video.read()
    if not ok:
            continue
    h, w = frame.shape[:2]
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w, x2)
    y2 = min(h, y2)
    if x2 <= x1 or y2 <= y1:
        continue
    boxes.setdefault(frame_no, []).append((x1, y1, x2, y2))
    crop=frame[y1:y2, x1:x2]
    crop = cv2.resize(crop, (32, 32))
    if name=="person":
        x.append(crop)
        y.append(1)
    else:
        x.append(crop)
        y.append(0)
print(sum(y))  
print(len(x), len(y))


def overlaps(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]

np.random.seed(0)
h = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
w = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
frames = list(boxes)
persons = sum(y)
need = persons - (len(y) - persons)
count = 0
while count < need:
    f = frames[np.random.randint(len(frames))]
    bx1, by1, bx2, by2 = boxes[f][np.random.randint(len(boxes[f]))]
    bw, bh = bx2 - bx1, by2 - by1
    if bw >= w or bh >= h:
        continue
    rx = np.random.randint(0, w - bw)
    ry = np.random.randint(0, h - bh)
    box = (rx, ry, rx + bw, ry + bh)
    if any(overlaps(box, b) for b in boxes[f]):
        continue
    video.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, frame = video.read()
    if not ok:
        continue
    crop = cv2.resize(frame[box[1]:box[3], box[0]:box[2]], (32, 32))
    x.append(crop)
    y.append(0)
    count += 1

np.savez("dataset.npz", X=np.array(x), y=np.array(y))
print(np.array(x).shape, np.array(y).shape)
print(sum(y), len(y) - sum(y))



