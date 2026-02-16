# Experiment runner: tests multiple models and collects comprehensive evaluation results
import json
import os
from pathlib import Path
from typing import List, Dict
from src.evaluator import ModelEvaluator
from config import IN_VIDEO_PATH, LINE_Y


def run_experiments(
    model_paths: List[str],
    video_path: str = IN_VIDEO_PATH,
    max_frames: int = None,
    output_dir: str = "./results",
    conf_threshold: float = 0.25
) -> Dict:
    results = {}
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    print(f"Running experiments on {len(model_paths)} models...")
    print(f"Video: {video_path}")
    print(f"Max frames: {max_frames if max_frames else 'All'}")
    print("-" * 60)
    
    for model_path in model_paths:
        if not os.path.exists(model_path):
            print(f"Warning: Model {model_path} not found, skipping...")
            continue
        
        model_name = Path(model_path).stem
        print(f"\nEvaluating: {model_name}")
        print("-" * 60)
        
        try:
            evaluator = ModelEvaluator(
                model_path=model_path,
                video_path=video_path,
                conf_threshold=conf_threshold
            )
            
            evaluation_results = evaluator.run_full_evaluation(
                max_frames=max_frames,
                include_counting=True
            )
            
            results[model_name] = evaluation_results
            
            output_file = output_path / f"{model_name}_results.json"
            with open(output_file, 'w') as f:
                json.dump(evaluation_results, f, indent=2)
            
            print(f"Results saved to: {output_file}")
            
        except Exception as e:
            print(f"Error evaluating {model_name}: {str(e)}")
            results[model_name] = {'error': str(e)}
    
    summary_file = output_path / "experiment_summary.json"
    with open(summary_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"Experiment complete! Summary saved to: {summary_file}")
    print(f"{'='*60}")
    
    return results


if __name__ == "__main__":
    model_paths = [
        "./models/yolov8n.pt",
        "./models/VisDrone_YOLO_x2.pt",
    ]
    
    results = run_experiments(
        model_paths=model_paths,
        max_frames=100,
        conf_threshold=0.25
    )
    
    print("\nQuick Summary:")
    for model_name, result in results.items():
        if 'error' not in result:
            det = result.get('detection', {})
            print(f"\n{model_name}:")
            print(f"  Avg FPS: {det.get('avg_fps', 0):.2f}")
            print(f"  Total Detections: {det.get('total_detections', 0)}")
            print(f"  Avg Detections/Frame: {det.get('avg_detections_per_frame', 0):.2f}")

