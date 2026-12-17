PRAGMA foreign_keys = ON;
CREATE TABLE sensor (
    id INTEGER PRIMARY KEY,
    label TEXT UNIQUE NOT NULL
);
CREATE TABLE reading (
    sensor_id INTEGER NOT NULL REFERENCES sensor(id),
    tick_ms INTEGER NOT NULL CHECK(tick_ms >= 0),
    speed REAL NOT NULL,
    PRIMARY KEY(sensor_id, tick_ms)
) WITHOUT ROWID;

CREATE VIEW acceleration AS
WITH pairs AS (
    SELECT *, lag(tick_ms) OVER w AS prev_tick, lag(speed) OVER w AS prev_speed
    FROM reading WINDOW w AS (PARTITION BY sensor_id ORDER BY tick_ms)
)
SELECT sensor_id, tick_ms, 1000.0 * (speed - prev_speed) / (tick_ms - prev_tick) AS mm_s2
FROM pairs WHERE prev_tick IS NOT NULL;
