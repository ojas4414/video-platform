from fastapi import FastAPI
import sqlite3

app=FastAPI()

@app.get("/health")
def health():
    return {"status":"ok"}


@app.get("/detections")

def detection():
    db=sqlite3.connect("events.db")
    db.row_factory = sqlite3.Row
    rows=db.execute("SELECT name, confidence, frame_no, x1, y1, x2, y2 FROM detections LIMIT 20").fetchall()
    return [dict(r) for r in rows]
    