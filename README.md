# video-incident-platform
The project  detects objects in a video file with the help of yolo model 

## How to run
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python detect.py
uvicorn api:app --reload
```

## What is stored
Two tables are created named videos and detections. videos table has id, filename, fps. In detections table we store  name,confidence,video_id,frame_no,x1,y1,x2,y2


## Limits
The limitations are that there is  no tracking yet, boxes only, weak detections are stored, one sample video

## Licence note
(Ultralytics is AGPL-3.0)