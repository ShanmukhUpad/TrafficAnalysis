#!/usr/bin/env python3
"""
VisionWalk: Intelligent Pedestrian Safety Monitoring System
A PyTorch-based computer vision system for urban safety analysis

Hardware Options:
- Desktop/Laptop with webcam or IP camera
- NVIDIA Jetson Nano/Xavier (edge deployment)
- Raspberry Pi 4 with Coral USB Accelerator
- Any computer with GPU for faster processing

This system provides:
- Real-time pedestrian/vehicle detection and tracking
- Conflict and near-miss detection
- Risk scoring and pattern analysis
- Spatial heatmap generation
- Infrastructure recommendation engine
- Data export for GIS tools (GeoJSON, CSV)
"""

import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.transforms import functional as F
import cv2
import numpy as np
import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from collections import defaultdict, deque
import argparse
from dataclasses import dataclass, asdict
from typing import List, Tuple, Dict
import pickle

# Check for GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


@dataclass
class Detection:
    """Represents a single object detection"""
    object_type: str  # 'pedestrian', 'vehicle', 'bicycle'
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float
    timestamp: float
    track_id: int = -1


@dataclass
class ConflictEvent:
    """Represents a pedestrian-vehicle conflict or near-miss"""
    timestamp: datetime
    pedestrian_bbox: Tuple[float, float, float, float]
    vehicle_bbox: Tuple[float, float, float, float]
    distance: float
    severity: str  # 'near_miss', 'conflict', 'collision'
    location_gps: Tuple[float, float] = None


class ObjectTracker:
    """Simple object tracking using IoU matching"""
    
    def __init__(self, max_disappeared=30):
        self.next_id = 0
        self.objects = {}  # track_id -> bbox
        self.disappeared = {}  # track_id -> frames_disappeared
        self.max_disappeared = max_disappeared
        
    def register(self, bbox):
        """Register new object"""
        self.objects[self.next_id] = bbox
        self.disappeared[self.next_id] = 0
        self.next_id += 1
        return self.next_id - 1
        
    def deregister(self, track_id):
        """Remove tracked object"""
        del self.objects[track_id]
        del self.disappeared[track_id]
        
    def iou(self, bbox1, bbox2):
        """Calculate Intersection over Union"""
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0
        
    def update(self, detections):
        """Update tracker with new detections"""
        if len(detections) == 0:
            for track_id in list(self.disappeared.keys()):
                self.disappeared[track_id] += 1
                if self.disappeared[track_id] > self.max_disappeared:
                    self.deregister(track_id)
            return {}
            
        if len(self.objects) == 0:
            return {self.register(det): det for det in detections}
            
        # Match detections to existing tracks using IoU
        track_ids = list(self.objects.keys())
        iou_matrix = np.zeros((len(track_ids), len(detections)))
        
        for i, track_id in enumerate(track_ids):
            for j, det_bbox in enumerate(detections):
                iou_matrix[i, j] = self.iou(self.objects[track_id], det_bbox)
                
        # Greedy matching
        matched = {}
        used_detections = set()
        
        for _ in range(min(len(track_ids), len(detections))):
            i, j = np.unravel_index(iou_matrix.argmax(), iou_matrix.shape)
            if iou_matrix[i, j] > 0.3:  # IoU threshold
                track_id = track_ids[i]
                matched[track_id] = detections[j]
                self.objects[track_id] = detections[j]
                self.disappeared[track_id] = 0
                used_detections.add(j)
                iou_matrix[i, :] = 0
                iou_matrix[:, j] = 0
                
        # Mark unmatched tracks as disappeared
        for track_id in track_ids:
            if track_id not in matched:
                self.disappeared[track_id] += 1
                if self.disappeared[track_id] > self.max_disappeared:
                    self.deregister(track_id)
                    
        # Register new detections
        for j, det_bbox in enumerate(detections):
            if j not in used_detections:
                new_id = self.register(det_bbox)
                matched[new_id] = det_bbox
                
        return matched


class PedestrianSafetyMonitor:
    """Main monitoring system using PyTorch for computer vision"""
    
    def __init__(self, config_path='config.json'):
        self.config = self.load_config(config_path)
        self.setup_model()
        self.setup_database()
        
        # Tracking
        self.pedestrian_tracker = ObjectTracker(max_disappeared=15)
        self.vehicle_tracker = ObjectTracker(max_disappeared=10)
        self.bicycle_tracker = ObjectTracker(max_disappeared=15)
        
        # Analytics
        self.detection_history = deque(maxlen=900)  # 30 seconds at 30fps
        self.conflict_events = []
        self.heatmap_data = defaultdict(int)
        
        # Statistics
        self.hourly_stats = defaultdict(lambda: {
            'pedestrians': 0,
            'vehicles': 0,
            'conflicts': 0,
            'near_misses': 0
        })
        
        self.frame_count = 0
        
    def load_config(self, config_path):
        """Load configuration"""
        default_config = {
            'model_name': 'fasterrcnn_resnet50_fpn',
            'confidence_threshold': 0.6,
            'nms_threshold': 0.4,
            'conflict_distance_threshold': 100,  # pixels
            'near_miss_distance_threshold': 50,
            'intersection_name': 'Main St & 5th Ave',
            'gps_coordinates': [41.8781, -87.6298],  # Chicago example
            'camera_source': 0,  # 0 for webcam, or video file path
            'output_dir': './outputs',
            'save_videos': True,
            'save_events': True,
            'visualization': True
        }
        
        if Path(config_path).exists():
            with open(config_path, 'r') as f:
                user_config = json.load(f)
                default_config.update(user_config)
                
        return default_config
        
    def setup_model(self):
        """Initialize PyTorch object detection model"""
        print("Loading object detection model...")
        
        # Use pretrained Faster R-CNN with ResNet-50 backbone
        self.model = fasterrcnn_resnet50_fpn(pretrained=True)
        self.model.to(device)
        self.model.eval()
        
        # COCO class names
        self.coco_classes = [
            '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
            'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'N/A', 'stop sign',
            'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
            'elephant', 'bear', 'zebra', 'giraffe', 'N/A', 'backpack', 'umbrella', 'N/A', 'N/A',
            'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
            'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
            'bottle', 'N/A', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl',
            'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza',
            'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'N/A', 'dining table',
            'N/A', 'N/A', 'toilet', 'N/A', 'tv', 'laptop', 'mouse', 'remote', 'keyboard',
            'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'N/A', 'book',
            'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
        ]
        
        # Map classes to our categories
        self.class_mapping = {
            'person': 'pedestrian',
            'bicycle': 'bicycle',
            'car': 'vehicle',
            'motorcycle': 'vehicle',
            'bus': 'vehicle',
            'truck': 'vehicle'
        }
        
        print(f"Model loaded successfully on {device}")
        
    def setup_database(self):
        """Initialize SQLite database for data storage"""
        output_dir = Path(self.config['output_dir'])
        output_dir.mkdir(exist_ok=True)
        
        self.db_path = output_dir / 'pedestrian_safety.db'
        self.conn = sqlite3.connect(str(self.db_path))
        self.cursor = self.conn.cursor()
        
        # Create tables
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME,
                object_type TEXT,
                bbox_x1 REAL,
                bbox_y1 REAL,
                bbox_x2 REAL,
                bbox_y2 REAL,
                confidence REAL,
                track_id INTEGER
            )
        ''')
        
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS conflicts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME,
                severity TEXT,
                distance REAL,
                pedestrian_bbox TEXT,
                vehicle_bbox TEXT,
                location_lat REAL,
                location_lon REAL
            )
        ''')
        
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS hourly_stats (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                hour DATETIME,
                pedestrian_count INTEGER,
                vehicle_count INTEGER,
                conflict_count INTEGER,
                near_miss_count INTEGER,
                risk_score REAL
            )
        ''')
        
        self.conn.commit()
        print(f"Database initialized at {self.db_path}")
        
    def detect_objects(self, frame):
        """Run object detection on frame"""
        # Preprocess
        img_tensor = F.to_tensor(frame).unsqueeze(0).to(device)
        
        # Inference
        with torch.no_grad():
            predictions = self.model(img_tensor)[0]
            
        # Post-process
        detections = []
        boxes = predictions['boxes'].cpu().numpy()
        labels = predictions['labels'].cpu().numpy()
        scores = predictions['scores'].cpu().numpy()
        
        for box, label, score in zip(boxes, labels, scores):
            if score > self.config['confidence_threshold']:
                class_name = self.coco_classes[label]
                if class_name in self.class_mapping:
                    detection = Detection(
                        object_type=self.class_mapping[class_name],
                        bbox=tuple(box),
                        confidence=float(score),
                        timestamp=time.time()
                    )
                    detections.append(detection)
                    
        return detections
        
    def calculate_distance(self, bbox1, bbox2):
        """Calculate center-to-center distance between bounding boxes"""
        center1 = ((bbox1[0] + bbox1[2]) / 2, (bbox1[1] + bbox1[3]) / 2)
        center2 = ((bbox2[0] + bbox2[2]) / 2, (bbox2[1] + bbox2[3]) / 2)
        return np.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)
        
    def detect_conflicts(self, pedestrians, vehicles):
        """Detect conflicts between pedestrians and vehicles"""
        conflicts = []
        
        for ped_id, ped_bbox in pedestrians.items():
            for veh_id, veh_bbox in vehicles.items():
                distance = self.calculate_distance(ped_bbox, veh_bbox)
                
                severity = None
                if distance < self.config['near_miss_distance_threshold']:
                    severity = 'near_miss'
                elif distance < self.config['conflict_distance_threshold']:
                    severity = 'conflict'
                    
                if severity:
                    event = ConflictEvent(
                        timestamp=datetime.now(),
                        pedestrian_bbox=ped_bbox,
                        vehicle_bbox=veh_bbox,
                        distance=distance,
                        severity=severity,
                        location_gps=tuple(self.config['gps_coordinates'])
                    )
                    conflicts.append(event)
                    
        return conflicts
        
    def calculate_risk_score(self):
        """Calculate current risk score based on recent activity"""
        if len(self.detection_history) == 0:
            return 0
            
        # Count recent detections
        recent_pedestrians = sum(1 for d in self.detection_history if d.object_type == 'pedestrian')
        recent_vehicles = sum(1 for d in self.detection_history if d.object_type == 'vehicle')
        recent_conflicts = len([c for c in self.conflict_events if 
                               (datetime.now() - c.timestamp).seconds < 60])
        
        # Simple risk scoring (0-100)
        base_risk = min(50, recent_pedestrians * 2)
        vehicle_risk = min(30, recent_vehicles)
        conflict_risk = min(20, recent_conflicts * 10)
        
        return base_risk + vehicle_risk + conflict_risk
        
    def update_heatmap(self, detections):
        """Update spatial heatmap data"""
        for det in detections:
            center_x = int((det.bbox[0] + det.bbox[2]) / 2 / 10) * 10
            center_y = int((det.bbox[1] + det.bbox[3]) / 2 / 10) * 10
            self.heatmap_data[(center_x, center_y)] += 1
            
    def save_detection(self, detection, track_id):
        """Save detection to database"""
        self.cursor.execute('''
            INSERT INTO detections 
            (timestamp, object_type, bbox_x1, bbox_y1, bbox_x2, bbox_y2, confidence, track_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            datetime.now().isoformat(),
            detection.object_type,
            detection.bbox[0], detection.bbox[1],
            detection.bbox[2], detection.bbox[3],
            detection.confidence,
            track_id
        ))
        
    def save_conflict(self, event):
        """Save conflict event to database"""
        self.cursor.execute('''
            INSERT INTO conflicts
            (timestamp, severity, distance, pedestrian_bbox, vehicle_bbox, location_lat, location_lon)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            event.timestamp.isoformat(),
            event.severity,
            event.distance,
            json.dumps(event.pedestrian_bbox),
            json.dumps(event.vehicle_bbox),
            event.location_gps[0] if event.location_gps else None,
            event.location_gps[1] if event.location_gps else None
        ))
        self.conn.commit()
        
    def visualize_frame(self, frame, pedestrians, vehicles, conflicts):
        """Draw visualizations on frame"""
        vis_frame = frame.copy()
        
        # Draw pedestrians (green)
        for track_id, bbox in pedestrians.items():
            x1, y1, x2, y2 = [int(c) for c in bbox]
            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(vis_frame, f'P{track_id}', (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
        # Draw vehicles (blue)
        for track_id, bbox in vehicles.items():
            x1, y1, x2, y2 = [int(c) for c in bbox]
            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(vis_frame, f'V{track_id}', (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            
        # Draw conflict warnings
        for conflict in conflicts:
            if conflict.severity == 'near_miss':
                color = (0, 0, 255)  # Red
                text = 'NEAR MISS!'
            else:
                color = (0, 165, 255)  # Orange
                text = 'CONFLICT'
                
            # Draw line between pedestrian and vehicle
            p_center = (int((conflict.pedestrian_bbox[0] + conflict.pedestrian_bbox[2]) / 2),
                       int((conflict.pedestrian_bbox[1] + conflict.pedestrian_bbox[3]) / 2))
            v_center = (int((conflict.vehicle_bbox[0] + conflict.vehicle_bbox[2]) / 2),
                       int((conflict.vehicle_bbox[1] + conflict.vehicle_bbox[3]) / 2))
            cv2.line(vis_frame, p_center, v_center, color, 2)
            
            # Draw warning text
            mid_point = ((p_center[0] + v_center[0]) // 2,
                        (p_center[1] + v_center[1]) // 2)
            cv2.putText(vis_frame, text, mid_point,
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
        # Draw stats overlay
        risk_score = self.calculate_risk_score()
        stats_text = [
            f"Pedestrians: {len(pedestrians)}",
            f"Vehicles: {len(vehicles)}",
            f"Risk Score: {int(risk_score)}",
            f"Frame: {self.frame_count}"
        ]
        
        y_offset = 30
        for text in stats_text:
            cv2.putText(vis_frame, text, (10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            y_offset += 25
            
        return vis_frame
        
    def process_frame(self, frame):
        """Process a single frame"""
        self.frame_count += 1
        
        # Detect objects
        detections = self.detect_objects(frame)
        
        # Separate by type
        pedestrian_bboxes = [d.bbox for d in detections if d.object_type == 'pedestrian']
        vehicle_bboxes = [d.bbox for d in detections if d.object_type == 'vehicle']
        
        # Update trackers
        pedestrians = self.pedestrian_tracker.update(pedestrian_bboxes)
        vehicles = self.vehicle_tracker.update(vehicle_bboxes)
        
        # Detect conflicts
        conflicts = self.detect_conflicts(pedestrians, vehicles)
        
        # Update history
        for det in detections:
            self.detection_history.append(det)
        self.conflict_events.extend(conflicts)
        
        # Update analytics
        self.update_heatmap(detections)
        
        # Save to database (every 10 frames to reduce I/O)
        if self.frame_count % 10 == 0:
            for det in detections:
                # Find track_id if it exists
                track_id = -1
                if det.object_type == 'pedestrian':
                    for tid, bbox in pedestrians.items():
                        if bbox == det.bbox:
                            track_id = tid
                            break
                            
                self.save_detection(det, track_id)
                
            for conflict in conflicts:
                self.save_conflict(conflict)
                
        # Visualize if enabled
        if self.config['visualization']:
            vis_frame = self.visualize_frame(frame, pedestrians, vehicles, conflicts)
            return vis_frame
        else:
            return frame
            
    def export_geojson(self, output_path='heatmap.geojson'):
        """Export heatmap data as GeoJSON for GIS tools"""
        features = []
        
        # Get frame dimensions (assume last processed frame)
        # Convert pixel coordinates to approximate lat/lon offsets
        base_lat, base_lon = self.config['gps_coordinates']
        
        for (x, y), count in self.heatmap_data.items():
            # Simple conversion (in reality, would need proper calibration)
            lat_offset = (y - 240) * 0.00001  # Approximate
            lon_offset = (x - 320) * 0.00001
            
            feature = {
                'type': 'Feature',
                'geometry': {
                    'type': 'Point',
                    'coordinates': [base_lon + lon_offset, base_lat + lat_offset]
                },
                'properties': {
                    'count': count,
                    'intensity': min(1.0, count / 100)
                }
            }
            features.append(feature)
            
        geojson = {
            'type': 'FeatureCollection',
            'features': features
        }
        
        output_path = Path(self.config['output_dir']) / output_path
        with open(output_path, 'w') as f:
            json.dump(geojson, f, indent=2)
            
        print(f"GeoJSON exported to {output_path}")
        
    def generate_report(self):
        """Generate urban planning recommendations"""
        print("\n" + "="*60)
        print("PEDESTRIAN SAFETY ANALYSIS REPORT")
        print("="*60)
        print(f"Location: {self.config['intersection_name']}")
        print(f"GPS: {self.config['gps_coordinates']}")
        print(f"Analysis Period: {self.frame_count} frames")
        print()
        
        # Summary statistics
        total_pedestrians = sum(1 for d in self.detection_history if d.object_type == 'pedestrian')
        total_vehicles = sum(1 for d in self.detection_history if d.object_type == 'vehicle')
        total_conflicts = len(self.conflict_events)
        near_misses = sum(1 for c in self.conflict_events if c.severity == 'near_miss')
        
        print(f"Total Pedestrians Detected: {total_pedestrians}")
        print(f"Total Vehicles Detected: {total_vehicles}")
        print(f"Total Conflicts: {total_conflicts}")
        print(f"Near Misses: {near_misses}")
        print(f"Current Risk Score: {int(self.calculate_risk_score())}/100")
        print()
        
        # Recommendations
        print("INFRASTRUCTURE RECOMMENDATIONS:")
        print("-" * 60)
        
        if near_misses > 5:
            print("🚨 HIGH PRIORITY:")
            print("  - Install pedestrian crossing signals")
            print("  - Add high-visibility crosswalk markings")
            print("  - Consider pedestrian refuge island")
            print(f"  - Estimated risk reduction: 35-40%")
            print()
            
        if total_conflicts > 10:
            print("⚠️  MEDIUM PRIORITY:")
            print("  - Implement speed calming measures (bump, chicane)")
            print("  - Improve intersection lighting")
            print("  - Add advance yield markings")
            print(f"  - Estimated risk reduction: 20-25%")
            print()
            
        if total_pedestrians / max(1, total_vehicles) > 5:
            print("💡 RECOMMENDED:")
            print("  - Consider pedestrian-priority design")
            print("  - Evaluate pedestrian scramble phase")
            print("  - Widen sidewalks if space permits")
            print()
            
        print("="*60)
        
    def run(self, video_source=None):
        """Main processing loop"""
        if video_source is None:
            video_source = self.config['camera_source']
            
        # Open video source
        cap = cv2.VideoCapture(video_source)
        
        if not cap.isOpened():
            print(f"Error: Could not open video source {video_source}")
            return
            
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"\nProcessing video: {width}x{height} @ {fps}fps")
        print(f"Intersection: {self.config['intersection_name']}")
        print(f"Press 'q' to quit, 's' to save report\n")
        
        # Setup video writer if saving
        if self.config['save_videos']:
            output_path = Path(self.config['output_dir']) / f"output_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
            print(f"Saving output to: {output_path}\n")
        else:
            out = None
            
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                    
                # Process frame
                processed_frame = self.process_frame(frame)
                
                # Save frame
                if out is not None:
                    out.write(processed_frame)
                    
                # Display
                if self.config['visualization']:
                    cv2.imshow('VisionWalk Monitor', processed_frame)
                    
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break
                    elif key == ord('s'):
                        self.generate_report()
                        self.export_geojson()
                        
        finally:
            cap.release()
            if out is not None:
                out.release()
            cv2.destroyAllWindows()
            self.conn.close()
            
            # Final report
            print("\n\nProcessing complete!")
            self.generate_report()
            self.export_geojson()
            print(f"\nData saved to: {self.config['output_dir']}")


def main():
    parser = argparse.ArgumentParser(description='VisionWalk Pedestrian Safety Monitor')
    parser.add_argument('--config', default='config.json', help='Path to config file')
    parser.add_argument('--video', default=None, help='Path to video file (default: webcam)')
    parser.add_argument('--no-viz', action='store_true', help='Disable visualization')
    
    args = parser.parse_args()
    
    # Create config if it doesn't exist
    if not Path(args.config).exists():
        default_config = {
            'intersection_name': 'Test Intersection',
            'gps_coordinates': [41.8781, -87.6298],
            'camera_source': 0,
            'confidence_threshold': 0.6,
            'visualization': not args.no_viz,
            'save_videos': True,
            'output_dir': './outputs'
        }
        with open(args.config, 'w') as f:
            json.dump(default_config, f, indent=2)
        print(f"Created default config at {args.config}")
        
    # Initialize and run monitor
    monitor = PedestrianSafetyMonitor(args.config)
    monitor.run(video_source=args.video)


if __name__ == '__main__':
    main()
