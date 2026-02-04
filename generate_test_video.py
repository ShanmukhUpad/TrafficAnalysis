#!/usr/bin/env python3
"""
Generate a synthetic traffic video for testing VisionWalk
Creates a simulated intersection with pedestrians and vehicles
"""

import cv2
import numpy as np
from datetime import datetime

def generate_test_video(output_path='test_traffic.mp4', duration_seconds=30, fps=30):
    """Generate a synthetic traffic video"""
    
    width, height = 640, 480
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    total_frames = duration_seconds * fps
    
    # Simulated objects
    pedestrians = []
    vehicles = []
    
    print(f"Generating {duration_seconds} second test video at {fps} fps...")
    print(f"Total frames: {total_frames}")
    
    for frame_num in range(total_frames):
        # Create blank frame
        frame = np.ones((height, width, 3), dtype=np.uint8) * 40
        
        # Draw road (horizontal)
        cv2.rectangle(frame, (0, 200), (width, 280), (50, 50, 50), -1)
        
        # Draw crosswalk
        for i in range(8):
            cv2.rectangle(frame, (280 + i*15, 200), (290 + i*15, 280), (200, 200, 200), -1)
        
        # Sidewalks
        cv2.rectangle(frame, (0, 0), (width, 195), (80, 80, 80), -1)
        cv2.rectangle(frame, (0, 285), (width, height), (80, 80, 80), -1)
        
        # Spawn pedestrians occasionally
        if frame_num % 60 == 0 and np.random.random() < 0.7:
            pedestrians.append({
                'x': -20,
                'y': 100 if np.random.random() < 0.5 else 350,
                'speed': np.random.uniform(1.5, 2.5),
                'color': (0, 255, 0)
            })
        
        # Spawn vehicles occasionally
        if frame_num % 40 == 0 and np.random.random() < 0.6:
            vehicles.append({
                'x': -30,
                'y': 240,
                'speed': np.random.uniform(3, 5),
                'color': (255, 100, 0)
            })
        
        # Update and draw pedestrians
        pedestrians_to_keep = []
        for ped in pedestrians:
            ped['x'] += ped['speed']
            
            if ped['x'] < width + 20:
                # Draw pedestrian as circle
                cv2.circle(frame, (int(ped['x']), int(ped['y'])), 8, ped['color'], -1)
                cv2.circle(frame, (int(ped['x']), int(ped['y'])), 10, (0, 200, 0), 2)
                pedestrians_to_keep.append(ped)
        pedestrians = pedestrians_to_keep
        
        # Update and draw vehicles
        vehicles_to_keep = []
        for veh in vehicles:
            veh['x'] += veh['speed']
            
            if veh['x'] < width + 30:
                # Draw vehicle as rectangle
                cv2.rectangle(frame, 
                            (int(veh['x']), int(veh['y']-10)),
                            (int(veh['x']+30), int(veh['y']+10)),
                            veh['color'], -1)
                cv2.rectangle(frame,
                            (int(veh['x']), int(veh['y']-10)),
                            (int(veh['x']+30), int(veh['y']+10)),
                            (200, 80, 0), 2)
                vehicles_to_keep.append(veh)
        vehicles = vehicles_to_keep
        
        # Add some "conflict" scenarios
        for ped in pedestrians:
            for veh in vehicles:
                dist = np.sqrt((ped['x'] - veh['x'])**2 + (ped['y'] - veh['y'])**2)
                if dist < 60:
                    # Draw warning line
                    cv2.line(frame,
                           (int(ped['x']), int(ped['y'])),
                           (int(veh['x']+15), int(veh['y'])),
                           (0, 0, 255), 2)
                    cv2.putText(frame, "CONFLICT!", 
                              (int((ped['x']+veh['x'])/2), int((ped['y']+veh['y'])/2)),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # Add timestamp
        timestamp = f"Frame: {frame_num}/{total_frames}"
        cv2.putText(frame, timestamp, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Add statistics
        stats = f"Peds: {len(pedestrians)} | Vehicles: {len(vehicles)}"
        cv2.putText(frame, stats, (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        out.write(frame)
        
        # Progress indicator
        if frame_num % 30 == 0:
            progress = (frame_num / total_frames) * 100
            print(f"Progress: {progress:.1f}%", end='\r')
    
    out.release()
    print(f"\n✅ Video generated: {output_path}")
    print(f"Now run: python visionwalk_monitor.py --video {output_path}")

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate test traffic video')
    parser.add_argument('--output', default='test_traffic.mp4', help='Output video path')
    parser.add_argument('--duration', type=int, default=30, help='Duration in seconds')
    parser.add_argument('--fps', type=int, default=30, help='Frames per second')
    
    args = parser.parse_args()
    
    generate_test_video(args.output, args.duration, args.fps)
