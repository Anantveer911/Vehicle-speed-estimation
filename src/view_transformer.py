# ViewTransformer module: converts camera view coordinates to top-down view for real-world distance calculations
import cv2
import numpy as np


class ViewTransformer:
    def __init__(self, source: np.ndarray, target: np.ndarray) -> None:
        self.source = source.astype(np.float32)
        self.target = target.astype(np.float32)
        self.transformation_matrix = cv2.getPerspectiveTransform(
            self.source, self.target
        )

    def transform_points(self, points: np.ndarray) -> np.ndarray:
        if points.size == 0:
            return points

        points = points.reshape(-1, 1, 2).astype(np.float32)
        transformed_points = cv2.perspectiveTransform(
            points, self.transformation_matrix
        )

        return transformed_points.reshape(-1, 2)
