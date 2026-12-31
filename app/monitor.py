"""Follow the stations of a fixed camera over time: how long each one charges, and how long a car blocks it.

A plug that stays in the car after a full charge still looks like charging. The wait is therefore
counted from the moment the plug leaves the car; knowing the real end of a charge needs data from the charger.
"""

from collections import deque

import cv2

STATES = {"station_bosta": "free", "station_sarj": "charging", "station_park": "blocked"}

MATCH_IOU = 0.3
MOTION_WIDTH = 640
MOTION_SECONDS = 0.5
MOTION_PIXEL_CHANGE = 20
MOTION_AREA = 0.05


def iou(a, b):
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


class Station:
    def __init__(self, number, bbox, state, now):
        self.number = number
        self.bbox = bbox
        self.state = None  # unknown until the first state is confirmed
        self.since = now
        self.after_charging = False
        self.candidate = state
        self.candidate_since = now
        self.totals = dict.fromkeys(STATES.values(), 0.0)


class StationMonitor:
    def __init__(self, wait_limit=300, confirm=2.0):
        """wait_limit: seconds a car may block a station. confirm: seconds a new state must last to be accepted."""
        self.wait_limit = wait_limit
        self.confirm = confirm
        self.stations = []
        self.events = []
        self.recent = deque()  # (time, small gray frame) of the last MOTION_SECONDS

    def update(self, frame, detections, now):
        """Add `moving` to the cars and `station` to the stations in detections. `now` is the time in seconds."""
        self._mark_moving_cars(frame, detections, now)

        seen = [det for det in detections if det["class_name"] in STATES]
        pairs = sorted(
            ((iou(station.bbox, det["bbox"]), i, j) for i, station in enumerate(self.stations) for j, det in enumerate(seen)),
            reverse=True,
        )
        used_stations, matches = set(), {}
        for overlap, i, j in pairs:
            if overlap >= MATCH_IOU and i not in used_stations and j not in matches:
                used_stations.add(i)
                matches[j] = self.stations[i]

        for j, det in enumerate(seen):
            state = STATES[det["class_name"]]
            station = matches.get(j)
            if station is None:
                station = Station(len(self.stations) + 1, det["bbox"], state, now)
                self.stations.append(station)
            station.bbox = det["bbox"]
            self._update_state(station, state, now)
            det["station"] = station

    def _update_state(self, station, state, now):
        if state == station.state:
            station.candidate = None
            return
        if state != station.candidate:
            station.candidate, station.candidate_since = state, now
        if now - station.candidate_since < self.confirm:
            return

        start = station.candidate_since
        if station.state:
            duration = start - station.since
            station.totals[station.state] += duration
            self.events.append((start, station.number, station.state, state, duration))
        station.after_charging = station.state == "charging" and state == "blocked"
        station.state, station.since, station.candidate = state, start, None

    def _mark_moving_cars(self, frame, detections, now):
        """Frame differencing: a car moves when enough pixels in its box changed in the last MOTION_SECONDS.

        Two consecutive frames are too similar to show a slowly parking car.
        """
        scale = MOTION_WIDTH / frame.shape[1]
        gray = cv2.cvtColor(cv2.resize(frame, None, fx=scale, fy=scale), cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        while len(self.recent) > 1 and now - self.recent[1][0] >= MOTION_SECONDS:
            self.recent.popleft()
        changed = cv2.absdiff(gray, self.recent[0][1]) > MOTION_PIXEL_CHANGE if self.recent else None
        self.recent.append((now, gray))
        for det in detections:
            if det["class_name"].startswith("car_"):
                x1, y1, x2, y2 = (int(v * scale) for v in det["bbox"])
                box = None if changed is None else changed[y1:y2, x1:x2]
                det["moving"] = box is not None and box.size > 0 and bool(box.mean() > MOTION_AREA)

    def overdue(self, now):
        """Stations blocked longer than the limit, longest first."""
        late = [s for s in self.stations if s.state == "blocked" and now - s.since >= self.wait_limit]
        return sorted(late, key=lambda station: station.since)

    def summary(self, now):
        """One line per station with the time spent in each state until now."""
        lines = []
        for station in self.stations:
            if station.state is None:
                continue
            totals = dict(station.totals)
            totals[station.state] += now - station.since
            lines.append(f"Station {station.number}: " + ", ".join(f"{name} {sec:.0f} s" for name, sec in totals.items()))
        return lines
