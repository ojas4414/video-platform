CREATE TABLE videos(
    id INTEGER PRIMARY KEY ,
    filename TEXT,
    fps REAL
    

);
CREATE TABLE detections(
    id INTEGER PRIMARY KEY,
    name TEXT ,
    confidence REAL,
    video_id INTEGER REFERENCES videos(id), --the value here must be an id that exists in video
    frame_no INTEGER,
    x1 INTEGER,
    y1 INTEGER,
    x2 INTEGER,
    y2 INTEGER
);

