import cv2 
from ultralytics import YOLO 
import sqlite3 

model =YOLO("yolo26n.pt")
video=cv2.VideoCapture("vtest.avi")
fps = video.get(cv2.CAP_PROP_FPS)
frame_no =0 
db=sqlite3.connect("events.db")
db.executescript(open("schema.sql").read())
cur = db.execute("INSERT INTO videos (filename,fps) VALUES (?,?)",("vtest.avi",fps))
video_id=cur.lastrowid

while True :
    ok,frame=video.read()
    if not ok :
        break
    if frame_no%10==0:
        result= model(frame,verbose=False)[0]
        print("frame",frame_no,"time",frame_no/fps,"shape",frame.shape)
        for box in result.boxes:
            name=model.names[int(box.cls)]
            conf=float(box.conf)
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
            cur=db.execute("INSERT INTO detections (name,confidence,video_id,frame_no,x1,y1,x2,y2) VALUES(?,?,?,?,?,?,?,?)",
                           (name,conf,video_id,frame_no,x1,y1,x2,y2))
            print("  ", name, round(conf, 2), x1, y1, x2, y2)
    frame_no+=1

video.release()
db.commit()

