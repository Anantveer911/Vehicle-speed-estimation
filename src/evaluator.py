# Evaluator module: calculates detection metrics, confusion matrices, and performance statistics
import numpy as np
import cv2
import supervision as sv
from ultralytics import YOLO
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
import time
import json


class ModelEvaluator:
    def __init__(self, model_path: str, video_path: str, conf_threshold: float = 0.25):
        self.model = YOLO(model_path)
        self.model_path = model_path
        self.video_path = video_path
        self.conf_threshold = conf_threshold
        self.video_info = sv.VideoInfo.from_video_path(video_path)
        self.tracker = sv.ByteTrack(frame_rate=self.video_info.fps)
        
        self.detection_stats = {
            'total_detections': 0,
            'total_frames': 0,
            'detections_per_frame': [],
            'inference_times': [],
            'class_distribution': defaultdict(int),
            'confidence_scores': [],
        }
        
        self.tracking_stats = {
            'unique_tracks': set(),
            'track_lengths': defaultdict(int),
            'track_durations': defaultdict(float),
        }
        
        self.counting_stats = {
            'total_count': 0,
            'in_count': 0,
            'out_count': 0,
        }
        
        self.speed_stats = {
            'speeds': [],
            'speed_per_track': defaultdict(list),
        }

    def evaluate_detection_metrics(self, max_frames: Optional[int] = None) -> Dict:
        frame_generator = sv.get_video_frames_generator(self.video_path)
        all_predictions = []
        all_confidences = []
        
        for frame_idx, frame in enumerate(frame_generator):
            if max_frames and frame_idx >= max_frames:
                break
                
            start_time = time.time()
            results = self.model(frame, verbose=False, conf=self.conf_threshold)[0]
            inference_time = time.time() - start_time
            
            detections = sv.Detections.from_ultralytics(results)
            
            self.detection_stats['total_frames'] += 1
            self.detection_stats['total_detections'] += len(detections)
            self.detection_stats['detections_per_frame'].append(len(detections))
            self.detection_stats['inference_times'].append(inference_time)
            
            for class_id, conf in zip(detections.class_id, detections.confidence):
                class_name = self.model.names[class_id]
                self.detection_stats['class_distribution'][class_name] += 1
                self.detection_stats['confidence_scores'].append(float(conf))
                all_predictions.append(class_name)
                all_confidences.append(float(conf))
        
        avg_fps = 1.0 / np.mean(self.detection_stats['inference_times']) if self.detection_stats['inference_times'] else 0
        avg_detections = np.mean(self.detection_stats['detections_per_frame']) if self.detection_stats['detections_per_frame'] else 0
        
        metrics = {
            'model_path': self.model_path,
            'total_frames': self.detection_stats['total_frames'],
            'total_detections': self.detection_stats['total_detections'],
            'avg_detections_per_frame': float(avg_detections),
            'avg_fps': float(avg_fps),
            'avg_inference_time_ms': float(np.mean(self.detection_stats['inference_times']) * 1000),
            'min_inference_time_ms': float(np.min(self.detection_stats['inference_times']) * 1000),
            'max_inference_time_ms': float(np.max(self.detection_stats['inference_times']) * 1000),
            'avg_confidence': float(np.mean(self.detection_stats['confidence_scores'])),
            'min_confidence': float(np.min(self.detection_stats['confidence_scores'])),
            'max_confidence': float(np.max(self.detection_stats['confidence_scores'])),
            'class_distribution': dict(self.detection_stats['class_distribution']),
        }
        
        return metrics

    def evaluate_tracking(self, max_frames: Optional[int] = None) -> Dict:
        frame_generator = sv.get_video_frames_generator(self.video_path)
        frame_times = {}
        
        for frame_idx, frame in enumerate(frame_generator):
            if max_frames and frame_idx >= max_frames:
                break
                
            results = self.model(frame, verbose=False, conf=self.conf_threshold)[0]
            detections = sv.Detections.from_ultralytics(results)
            detections = self.tracker.update_with_detections(detections)
            
            current_time = frame_idx / self.video_info.fps
            
            for tracker_id in detections.tracker_id:
                if tracker_id is not None:
                    self.tracking_stats['unique_tracks'].add(tracker_id)
                    self.tracking_stats['track_lengths'][tracker_id] += 1
                    if tracker_id not in frame_times:
                        frame_times[tracker_id] = current_time
                    self.tracking_stats['track_durations'][tracker_id] = current_time - frame_times[tracker_id]
        
        avg_track_length = np.mean(list(self.tracking_stats['track_lengths'].values())) if self.tracking_stats['track_lengths'] else 0
        avg_track_duration = np.mean(list(self.tracking_stats['track_durations'].values())) if self.tracking_stats['track_durations'] else 0
        
        metrics = {
            'unique_tracks': len(self.tracking_stats['unique_tracks']),
            'avg_track_length': float(avg_track_length),
            'avg_track_duration_seconds': float(avg_track_duration),
            'max_track_length': int(max(self.tracking_stats['track_lengths'].values())) if self.tracking_stats['track_lengths'] else 0,
            'min_track_length': int(min(self.tracking_stats['track_lengths'].values())) if self.tracking_stats['track_lengths'] else 0,
        }
        
        return metrics

    def evaluate_counting(self, line_y: int, max_frames: Optional[int] = None) -> Dict:
        from config import SOURCE_POINTS, TARGET_POINTS
        from src import ViewTransformer, SpeedEstimator
        
        offset = 55
        start = sv.Point(offset, line_y)
        end = sv.Point(self.video_info.width - offset, line_y)
        line_zone = sv.LineZone(start, end, minimum_crossing_threshold=1)
        
        SOURCE = np.array(SOURCE_POINTS)
        TARGET = np.array(TARGET_POINTS)
        view_transformer = ViewTransformer(SOURCE, TARGET)
        speed_estimator = SpeedEstimator(fps=self.video_info.fps, view_transformer=view_transformer)
        
        frame_generator = sv.get_video_frames_generator(self.video_path)
        
        for frame_idx, frame in enumerate(frame_generator):
            if max_frames and frame_idx >= max_frames:
                break
                
            results = self.model(frame, verbose=False, conf=self.conf_threshold)[0]
            detections = sv.Detections.from_ultralytics(results)
            detections = self.tracker.update_with_detections(detections)
            line_zone.trigger(detections)
            detections = speed_estimator.update(detections)
            
            for tracker_id, speed in zip(detections.tracker_id, detections.data.get('speed', [])):
                if speed and speed > 0:
                    self.speed_stats['speeds'].append(speed)
                    if tracker_id:
                        self.speed_stats['speed_per_track'][tracker_id].append(speed)
        
        self.counting_stats['total_count'] = line_zone.in_count + line_zone.out_count
        self.counting_stats['in_count'] = line_zone.in_count
        self.counting_stats['out_count'] = line_zone.out_count
        
        avg_speed = np.mean(self.speed_stats['speeds']) if self.speed_stats['speeds'] else 0
        max_speed = np.max(self.speed_stats['speeds']) if self.speed_stats['speeds'] else 0
        min_speed = np.min(self.speed_stats['speeds']) if self.speed_stats['speeds'] else 0
        
        metrics = {
            'total_vehicles_counted': self.counting_stats['total_count'],
            'in_count': self.counting_stats['in_count'],
            'out_count': self.counting_stats['out_count'],
            'avg_speed_kmh': float(avg_speed),
            'max_speed_kmh': float(max_speed),
            'min_speed_kmh': float(min_speed),
            'speed_measurements': len(self.speed_stats['speeds']),
        }
        
        return metrics

    def generate_class_distribution_matrix(self, max_frames: Optional[int] = None) -> Tuple[np.ndarray, List[str]]:
        frame_generator = sv.get_video_frames_generator(self.video_path)
        class_counts = defaultdict(int)
        
        for frame_idx, frame in enumerate(frame_generator):
            if max_frames and frame_idx >= max_frames:
                break
                
            results = self.model(frame, verbose=False, conf=self.conf_threshold)[0]
            detections = sv.Detections.from_ultralytics(results)
            
            for class_id in detections.class_id:
                class_name = self.model.names[class_id]
                class_counts[class_name] += 1
        
        unique_classes = sorted(list(class_counts.keys()))
        
        if not unique_classes:
            return np.array([]), []
        
        counts = [class_counts[cls] for cls in unique_classes]
        cm = np.diag(counts)
        
        return cm, unique_classes

    def run_full_evaluation(self, max_frames: Optional[int] = None, include_counting: bool = True) -> Dict:
        print(f"Evaluating model: {self.model_path}")
        
        detection_metrics = self.evaluate_detection_metrics(max_frames)
        tracking_metrics = self.evaluate_tracking(max_frames)
        
        results = {
            'detection': detection_metrics,
            'tracking': tracking_metrics,
        }
        
        if include_counting:
            from config import LINE_Y
            counting_metrics = self.evaluate_counting(LINE_Y, max_frames)
            results['counting'] = counting_metrics
        
        return results

