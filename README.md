# VisionWalk: Intelligent Pedestrian Safety Monitoring System

A PyTorch-based computer vision system that combines AI, urban planning, and GIS to improve pedestrian safety at intersections.

## 🎯 What This System Does

**Computer Vision (PyTorch)**: 
- Real-time pedestrian and vehicle detection using Faster R-CNN
- Object tracking across frames
- Conflict and near-miss detection

**Data Science**: 
- Risk score calculation based on traffic patterns
- Statistical analysis of pedestrian/vehicle interactions
- Pattern recognition for high-risk scenarios

**GIS Integration**: 
- GPS-tagged incident recording
- Heatmap generation (exportable as GeoJSON)
- Spatial analysis of conflict zones

**Urban Planning**: 
- Automated infrastructure recommendations
- Evidence-based intervention suggestions
- ROI estimates for safety improvements

**HCI**: 
- Real-time visual feedback
- Intuitive status displays
- Command-line interface for deployment

---

## 🛠️ Hardware Setup Options

### Option 1: Desktop/Laptop (Easiest for Testing)
```
✅ Any computer with:
   - Webcam or USB camera
   - 8GB+ RAM
   - GPU recommended (NVIDIA for CUDA acceleration)
```

### Option 2: NVIDIA Jetson (Edge Deployment)
```
✅ Jetson Nano, Xavier NX, or Orin
   - Built-in GPU acceleration
   - Perfect for outdoor deployment
   - Low power consumption (10-15W)
   - Can run off solar panels
```

### Option 3: Raspberry Pi Setup
```
✅ Raspberry Pi 4 (4GB or 8GB)
   - Pi Camera Module v2 or USB webcam
   - Optional: Google Coral USB Accelerator for AI speedup
   - MicroSD card (32GB+)
   - Weatherproof enclosure for outdoor use
```

### Optional Add-ons:
- GPS module (USB or UART) for precise location tracking
- LED status indicators
- Small OLED display for local stats
- 4G/LTE modem for remote data transmission

---

## 📦 Installation

### 1. Install Python Dependencies

```bash
# Create virtual environment (recommended)
python3 -m venv visionwalk-env
source visionwalk-env/bin/activate  # On Windows: visionwalk-env\Scripts\activate

# Install requirements
pip install -r requirements.txt
```

### 2. For NVIDIA GPUs (optional but recommended)
```bash
# Install CUDA-enabled PyTorch
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### 3. Test Installation
```bash
python visionwalk_monitor.py --help
```

---

## 🚀 Quick Start

### Run with Webcam (Default)
```bash
python visionwalk_monitor.py
```

### Run with Video File
```bash
python visionwalk_monitor.py --video path/to/traffic_video.mp4
```

### Run Without Visualization (Headless Mode)
```bash
python visionwalk_monitor.py --no-viz --video traffic.mp4
```

### Custom Configuration
```bash
python visionwalk_monitor.py --config my_intersection.json
```

---

## ⚙️ Configuration

Edit `config.json` to customize:

```json
{
  "intersection_name": "Main St & 5th Ave",
  "gps_coordinates": [41.8781, -87.6298],
  "camera_source": 0,
  "confidence_threshold": 0.6,
  "conflict_distance_threshold": 100,
  "near_miss_distance_threshold": 50,
  "visualization": true,
  "save_videos": true,
  "output_dir": "./outputs"
}
```

**Key Parameters:**
- `camera_source`: 0 for webcam, or path to video file, or RTSP stream URL
- `confidence_threshold`: Detection confidence (0.0-1.0, higher = fewer false positives)
- `conflict_distance_threshold`: Pixels to consider pedestrian-vehicle conflict
- `gps_coordinates`: [latitude, longitude] for GIS mapping

---

## 📊 Outputs

The system generates multiple outputs in the `outputs/` directory:

### 1. SQLite Database (`pedestrian_safety.db`)
- All detections with timestamps and bounding boxes
- Conflict events with severity ratings
- Hourly statistics

### 2. Video Output (`output_YYYYMMDD_HHMMSS.mp4`)
- Processed video with bounding boxes
- Conflict warnings highlighted
- Real-time statistics overlay

### 3. GeoJSON Heatmap (`heatmap.geojson`)
- Spatial distribution of pedestrian activity
- Compatible with QGIS, ArcGIS, Google Earth
- Import into any GIS tool for further analysis

### 4. Analysis Report (Terminal Output)
```
PEDESTRIAN SAFETY ANALYSIS REPORT
==================================================
Location: Main St & 5th Ave
Total Pedestrians: 147
Total Vehicles: 89
Conflicts: 23
Near Misses: 7
Risk Score: 68/100

INFRASTRUCTURE RECOMMENDATIONS:
🚨 HIGH PRIORITY:
  - Install pedestrian crossing signals
  - Add high-visibility crosswalk markings
  - Estimated risk reduction: 35-40%
```

---

## 🎓 Use Cases

### 1. **Urban Planning Departments**
Deploy at proposed intersection redesigns to gather baseline data and validate improvement impacts.

### 2. **Research Projects**
Collect quantitative data on pedestrian-vehicle interactions for academic studies.

### 3. **Traffic Safety Studies**
Identify high-risk locations and justify budget allocation for safety improvements.

### 4. **Vision Zero Initiatives**
Monitor progress toward eliminating traffic fatalities with objective metrics.

### 5. **Smart City Deployments**
Integrate with city-wide IoT infrastructure for real-time safety monitoring.

---

## 🔧 Advanced Usage

### Analyzing Existing Video Footage
```bash
# Process traffic camera footage
python visionwalk_monitor.py --video city_camera_feed.mp4

# Batch process multiple videos
for video in *.mp4; do
    python visionwalk_monitor.py --video "$video" --no-viz
done
```

### Connecting to IP Camera
```python
# Edit config.json:
{
  "camera_source": "rtsp://username:password@camera-ip:554/stream"
}
```

### Extracting Data for Analysis
```python
import sqlite3
import pandas as pd

# Load detection data
conn = sqlite3.connect('outputs/pedestrian_safety.db')
detections = pd.read_sql_query("SELECT * FROM detections", conn)
conflicts = pd.read_sql_query("SELECT * FROM conflicts", conn)

# Analyze peak hours
hourly = detections.groupby(pd.to_datetime(detections['timestamp']).dt.hour).size()
print(hourly)
```

### GIS Workflow
1. Run system to generate `heatmap.geojson`
2. Import into QGIS or ArcGIS
3. Overlay with street network, demographic data, existing infrastructure
4. Generate publication-ready maps for city council presentations

---

## 📈 Performance Optimization

### For Faster Processing
- Use GPU (CUDA) if available
- Lower `confidence_threshold` slightly
- Reduce video resolution before processing
- Process every Nth frame: modify `if self.frame_count % 2 == 0:` in code

### For Higher Accuracy
- Increase `confidence_threshold` to 0.7-0.8
- Use larger model (ResNet-101 instead of ResNet-50)
- Train on custom dataset specific to your intersection

---

## 🔬 Technical Details

### Model Architecture
- **Base**: Faster R-CNN with ResNet-50 FPN backbone
- **Pretrained on**: COCO dataset (80 object classes)
- **Inference Speed**: ~15-30 FPS on modern GPU, ~2-5 FPS on CPU
- **Detection Classes Used**: person, car, truck, bus, motorcycle, bicycle

### Tracking Algorithm
- IoU-based simple tracker
- Handles occlusions for up to 30 frames
- Assigns unique IDs to each pedestrian/vehicle

### Risk Scoring
```
Risk = Base_Risk + Vehicle_Risk + Conflict_Risk
Base_Risk = min(50, pedestrian_count × 2)
Vehicle_Risk = min(30, vehicle_count)
Conflict_Risk = min(20, recent_conflicts × 10)
```

---

## 🌍 Real-World Deployment Tips

### Weatherproofing
- Use IP65-rated camera enclosures
- Keep electronics in ventilated waterproof box
- Add desiccant packets to prevent condensation

### Power Management
- For remote locations: 12V battery + solar panel (50W+)
- Include charge controller with low-voltage cutoff
- Budget ~15W continuous for Jetson Nano setup

### Mounting
- Mount camera 3-5 meters high for optimal view
- Angle down 15-30 degrees to capture pedestrian zone
- Avoid backlighting (sun behind camera view)

### Data Collection Strategy
- Run 24/7 for at least 2 weeks for representative sample
- Capture weekday vs. weekend patterns
- Include weather variations (rain, snow, clear)

### Legal Considerations
- Check local laws on video surveillance and privacy
- Post signage if required ("Area under video monitoring")
- Anonymize data (no face storage, only bounding boxes)
- Follow GDPR/privacy regulations in your jurisdiction

---

## 🤝 Contributing & Customization

### Adding New Detection Classes
Modify `class_mapping` in code to include additional objects like:
- Scooters, wheelchairs, strollers
- Emergency vehicles
- Delivery robots

### Custom Risk Models
Replace `calculate_risk_score()` function with your own algorithm based on local traffic patterns.

### Integration with Smart City Platforms
Export data via API or message queue (MQTT, RabbitMQ) for real-time dashboards.

---

## 📚 Further Reading

- **Computer Vision**: "Deep Learning for Computer Vision" - Rajalingappaa Shanmugamani
- **Urban Planning**: "Walkable City" - Jeff Speck
- **GIS Analysis**: QGIS documentation (https://qgis.org/en/docs/)
- **PyTorch**: Official tutorials (https://pytorch.org/tutorials/)

---

## 🐛 Troubleshooting

**Issue**: Low FPS / Slow processing
- **Solution**: Use GPU, reduce resolution, or process fewer frames

**Issue**: Too many false detections
- **Solution**: Increase `confidence_threshold` in config

**Issue**: Missing detections
- **Solution**: Lower `confidence_threshold` or improve lighting

**Issue**: Camera not detected
- **Solution**: Check `camera_source` value (try 0, 1, 2, or full path)

**Issue**: Out of memory error
- **Solution**: Reduce batch processing or use smaller model

---

## 📧 Questions?

This is a complete, deployable system. You can:
1. ✅ Run it on any computer with a webcam RIGHT NOW
2. ✅ Deploy it on edge devices (Jetson, RPi)
3. ✅ Process existing traffic camera footage
4. ✅ Generate real urban planning recommendations
5. ✅ Export GIS data for spatial analysis

No web development needed - just pure Python, PyTorch, and computer vision! 🚀
