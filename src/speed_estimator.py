# SpeedEstimator module: calculates vehicle speed in km/h from position history using perspective-transformed coordinates
import numpy as np
import supervision as sv
from collections import defaultdict, deque
from .view_transformer import ViewTransformer


class SpeedEstimator:
    def __init__(
        self,
        fps: int,
        view_transformer: ViewTransformer,
        max_history_seconds: int = 1,
    ):
        self.fps = fps
        self.view_transformer = view_transformer
        self.coordinates = defaultdict(
            lambda: deque(maxlen=int(fps * max_history_seconds))
        )

    def calculate_speed(self, tracker_id: int) -> float | None:
        coords = self.coordinates[tracker_id]
        if len(coords) > self.fps / 2:
            start, end = coords[0], coords[-1]
            distance = np.linalg.norm(end - start)
            time = len(coords) / self.fps
            speed = (distance / time) * 3.6
            return int(speed)
        return None

    def update(self, detections: sv.Detections) -> sv.Detections:
        points = detections.get_anchors_coordinates(anchor=sv.Position.BOTTOM_CENTER)
        points = self.view_transformer.transform_points(points)

        speeds_for_frame = []
        for tracker_id, point in zip(detections.tracker_id, points):
            self.coordinates[tracker_id].append(point)
            speed = self.calculate_speed(tracker_id)
            speeds_for_frame.append(speed if speed else 0)

        detections.data["speed"] = np.array(speeds_for_frame)
        return detections
