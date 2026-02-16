# Comparative model analysis: generates confusion matrices, metrics comparison, and visualizations
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List
import pandas as pd
from src.evaluator import ModelEvaluator
from config import IN_VIDEO_PATH


def load_results(results_dir: str = "./results") -> Dict:
    results = {}
    results_path = Path(results_dir)
    
    for json_file in results_path.glob("*_results.json"):
        model_name = json_file.stem.replace("_results", "")
        with open(json_file, 'r') as f:
            results[model_name] = json.load(f)
    
    return results


def create_confusion_matrices(results: Dict, output_dir: str = "./results/visualizations"):
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)
    
    for model_name, result in results.items():
        if 'error' in result:
            continue
        
        try:
            evaluator = ModelEvaluator(
                model_path=f"./models/{model_name}.pt",
                video_path=IN_VIDEO_PATH,
                conf_threshold=0.25
            )
            
            cm, classes = evaluator.generate_class_distribution_matrix(max_frames=100)
            
            plt.figure(figsize=(10, 8))
            if len(classes) > 0 and cm.size > 0:
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
                plt.title(f'Class Distribution Matrix - {model_name}', fontsize=14, fontweight='bold')
                plt.ylabel('Class', fontsize=12)
                plt.xlabel('Class', fontsize=12)
            else:
                plt.text(0.5, 0.5, 'No detections found', ha='center', va='center', fontsize=14)
                plt.title(f'Class Distribution Matrix - {model_name}', fontsize=14, fontweight='bold')
            plt.tight_layout()
            
            output_file = output_path / f"{model_name}_confusion_matrix.png"
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"Confusion matrix saved: {output_file}")
            
        except Exception as e:
            print(f"Error creating confusion matrix for {model_name}: {str(e)}")


def create_metrics_comparison(results: Dict, output_dir: str = "./results/visualizations"):
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)
    
    metrics_data = []
    
    for model_name, result in results.items():
        if 'error' in result:
            continue
        
        det = result.get('detection', {})
        track = result.get('tracking', {})
        count = result.get('counting', {})
        
        metrics_data.append({
            'Model': model_name,
            'Avg FPS': det.get('avg_fps', 0),
            'Avg Inference Time (ms)': det.get('avg_inference_time_ms', 0),
            'Total Detections': det.get('total_detections', 0),
            'Avg Detections/Frame': det.get('avg_detections_per_frame', 0),
            'Avg Confidence': det.get('avg_confidence', 0),
            'Unique Tracks': track.get('unique_tracks', 0),
            'Avg Track Length': track.get('avg_track_length', 0),
            'Vehicles Counted': count.get('total_vehicles_counted', 0),
            'Avg Speed (km/h)': count.get('avg_speed_kmh', 0),
        })
    
    if not metrics_data:
        print("No metrics data to compare")
        return
    
    df = pd.DataFrame(metrics_data)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Model Comparison', fontsize=16, fontweight='bold')
    
    metrics_to_plot = [
        ('Avg FPS', 'Performance (FPS)'),
        ('Avg Inference Time (ms)', 'Inference Time (ms)'),
        ('Total Detections', 'Total Detections'),
        ('Avg Detections/Frame', 'Detections per Frame'),
        ('Unique Tracks', 'Unique Tracks'),
        ('Vehicles Counted', 'Vehicles Counted'),
    ]
    
    for idx, (metric, title) in enumerate(metrics_to_plot):
        ax = axes[idx // 3, idx % 3]
        df.plot(x='Model', y=metric, kind='bar', ax=ax, legend=False, color='steelblue')
        ax.set_title(title, fontweight='bold')
        ax.set_ylabel(metric)
        ax.tick_params(axis='x', rotation=45)
        ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    output_file = output_path / "metrics_comparison.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Metrics comparison saved: {output_file}")
    
    csv_file = output_path / "metrics_comparison.csv"
    df.to_csv(csv_file, index=False)
    print(f"Metrics CSV saved: {csv_file}")


def create_performance_radar_chart(results: Dict, output_dir: str = "./results/visualizations"):
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)
    
    categories = ['FPS', 'Detections', 'Tracks', 'Counting', 'Confidence']
    
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]
    
    for model_name, result in results.items():
        if 'error' in result:
            continue
        
        det = result.get('detection', {})
        track = result.get('tracking', {})
        count = result.get('counting', {})
        
        values = [
            min(det.get('avg_fps', 0) / 30, 1.0) * 100,
            min(det.get('avg_detections_per_frame', 0) / 10, 1.0) * 100,
            min(track.get('unique_tracks', 0) / 50, 1.0) * 100,
            min(count.get('total_vehicles_counted', 0) / 30, 1.0) * 100,
            det.get('avg_confidence', 0) * 100,
        ]
        values += values[:1]
        
        ax.plot(angles, values, 'o-', linewidth=2, label=model_name)
        ax.fill(angles, values, alpha=0.25)
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories)
    ax.set_ylim(0, 100)
    ax.set_title('Model Performance Radar Chart', size=14, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    ax.grid(True)
    
    output_file = output_path / "performance_radar.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Radar chart saved: {output_file}")


def create_class_distribution_comparison(results: Dict, output_dir: str = "./results/visualizations"):
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)
    
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 6))
    if len(results) == 1:
        axes = [axes]
    
    for idx, (model_name, result) in enumerate(results.items()):
        if 'error' in result:
            continue
        
        class_dist = result.get('detection', {}).get('class_distribution', {})
        
        if not class_dist:
            continue
        
        ax = axes[idx]
        classes = list(class_dist.keys())
        counts = list(class_dist.values())
        
        ax.bar(classes, counts, color='steelblue', alpha=0.7)
        ax.set_title(f'Class Distribution - {model_name}', fontweight='bold')
        ax.set_xlabel('Vehicle Class')
        ax.set_ylabel('Count')
        ax.tick_params(axis='x', rotation=45)
        ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    output_file = output_path / "class_distribution.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Class distribution saved: {output_file}")


def generate_comparative_report(results: Dict, output_dir: str = "./results"):
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)
    
    report_file = output_path / "comparative_analysis_report.txt"
    
    with open(report_file, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("COMPARATIVE MODEL ANALYSIS REPORT\n")
        f.write("=" * 80 + "\n\n")
        
        for model_name, result in results.items():
            if 'error' in result:
                f.write(f"\n{model_name}: ERROR - {result['error']}\n")
                continue
            
            f.write(f"\n{'='*80}\n")
            f.write(f"MODEL: {model_name}\n")
            f.write(f"{'='*80}\n\n")
            
            det = result.get('detection', {})
            track = result.get('tracking', {})
            count = result.get('counting', {})
            
            f.write("DETECTION METRICS:\n")
            f.write(f"  Total Frames Processed: {det.get('total_frames', 0)}\n")
            f.write(f"  Total Detections: {det.get('total_detections', 0)}\n")
            f.write(f"  Avg Detections per Frame: {det.get('avg_detections_per_frame', 0):.2f}\n")
            f.write(f"  Average FPS: {det.get('avg_fps', 0):.2f}\n")
            f.write(f"  Avg Inference Time: {det.get('avg_inference_time_ms', 0):.2f} ms\n")
            f.write(f"  Min Inference Time: {det.get('min_inference_time_ms', 0):.2f} ms\n")
            f.write(f"  Max Inference Time: {det.get('max_inference_time_ms', 0):.2f} ms\n")
            f.write(f"  Average Confidence: {det.get('avg_confidence', 0):.3f}\n")
            f.write(f"  Confidence Range: [{det.get('min_confidence', 0):.3f}, {det.get('max_confidence', 0):.3f}]\n")
            
            f.write("\nTRACKING METRICS:\n")
            f.write(f"  Unique Tracks: {track.get('unique_tracks', 0)}\n")
            f.write(f"  Avg Track Length: {track.get('avg_track_length', 0):.2f} frames\n")
            f.write(f"  Avg Track Duration: {track.get('avg_track_duration_seconds', 0):.2f} seconds\n")
            f.write(f"  Max Track Length: {track.get('max_track_length', 0)} frames\n")
            f.write(f"  Min Track Length: {track.get('min_track_length', 0)} frames\n")
            
            f.write("\nCOUNTING & SPEED METRICS:\n")
            f.write(f"  Total Vehicles Counted: {count.get('total_vehicles_counted', 0)}\n")
            f.write(f"  In Count: {count.get('in_count', 0)}\n")
            f.write(f"  Out Count: {count.get('out_count', 0)}\n")
            f.write(f"  Average Speed: {count.get('avg_speed_kmh', 0):.2f} km/h\n")
            f.write(f"  Speed Range: [{count.get('min_speed_kmh', 0):.2f}, {count.get('max_speed_kmh', 0):.2f}] km/h\n")
            f.write(f"  Speed Measurements: {count.get('speed_measurements', 0)}\n")
            
            class_dist = det.get('class_distribution', {})
            if class_dist:
                f.write("\nCLASS DISTRIBUTION:\n")
                for class_name, count_val in sorted(class_dist.items(), key=lambda x: x[1], reverse=True):
                    f.write(f"  {class_name}: {count_val}\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("BEST MODEL SELECTION:\n")
        f.write("=" * 80 + "\n\n")
        
        best_fps = max(results.items(), key=lambda x: x[1].get('detection', {}).get('avg_fps', 0) if 'error' not in x[1] else 0)
        best_detections = max(results.items(), key=lambda x: x[1].get('detection', {}).get('total_detections', 0) if 'error' not in x[1] else 0)
        best_tracks = max(results.items(), key=lambda x: x[1].get('tracking', {}).get('unique_tracks', 0) if 'error' not in x[1] else 0)
        
        f.write(f"Best FPS: {best_fps[0]} ({best_fps[1].get('detection', {}).get('avg_fps', 0):.2f} FPS)\n")
        f.write(f"Most Detections: {best_detections[0]} ({best_detections[1].get('detection', {}).get('total_detections', 0)} detections)\n")
        f.write(f"Most Tracks: {best_tracks[0]} ({best_tracks[1].get('tracking', {}).get('unique_tracks', 0)} tracks)\n")
    
    print(f"Comparative report saved: {report_file}")


if __name__ == "__main__":
    results_dir = "./results"
    
    print("Loading evaluation results...")
    results = load_results(results_dir)
    
    if not results:
        print("No results found. Please run experiment.py first.")
        exit(1)
    
    print(f"Found results for {len(results)} models")
    print("\nGenerating visualizations and reports...")
    
    create_confusion_matrices(results)
    create_metrics_comparison(results)
    create_performance_radar_chart(results)
    create_class_distribution_comparison(results)
    generate_comparative_report(results)
    
    print("\n" + "="*60)
    print("Comparative analysis complete!")
    print(f"All outputs saved to: {results_dir}/visualizations/")
    print("="*60)

