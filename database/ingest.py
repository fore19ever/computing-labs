"""Replay framed encoder messages into an in-memory SQLite database."""
import json
import sqlite3
from pathlib import Path
from network.framing import Decoder, encode


def create():
    db = sqlite3.connect(":memory:")
    db.executescript(Path(__file__).with_name("schema.sql").read_text())
    with db:
        db.executemany("INSERT INTO sensor VALUES (?,?)", [(1, "left"), (2, "right")])
    return db


def ingest(db, chunks):
    decoder = Decoder()
    with db:
        for chunk in chunks:
            for frame in decoder.feed(chunk):
                rec = json.loads(frame)
                db.execute("INSERT INTO reading VALUES (?,?,?)",
                           (rec["sensor"], rec["ms"], rec["speed"]))
        decoder.finish()


if __name__ == "__main__":
    data = b"".join(encode(json.dumps(dict(sensor=1, ms=t, speed=v)).encode())
                    for t, v in [(0, 0), (100, 10), (250, 40)])
    db = create()
    ingest(db, (data[i:i+7] for i in range(0, len(data), 7)))
    print(db.execute("SELECT * FROM acceleration ORDER BY tick_ms").fetchall())
    db.close()
