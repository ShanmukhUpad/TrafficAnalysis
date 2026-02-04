#!/usr/bin/env python3
"""
VisionWalk Data Analysis Tool
Analyze collected pedestrian safety data and generate insights

This script provides data science capabilities:
- Temporal pattern analysis
- Risk modeling
- Statistical reporting
- Visualization generation
"""

import sqlite3
import pandas as pd
import numpy as np
import json
from datetime import datetime, timedelta
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict


class SafetyDataAnalyzer:
    """Analyze pedestrian safety data collected by VisionWalk"""
    
    def __init__(self, db_path='outputs/pedestrian_safety.db'):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        
    def load_data(self):
        """Load data from database into pandas DataFrames"""
        self.detections = pd.read_sql_query(
            "SELECT * FROM detections", 
            self.conn,
            parse_dates=['timestamp']
        )
        
        self.conflicts = pd.read_sql_query(
            "SELECT * FROM conflicts", 
            self.conn,
            parse_dates=['timestamp']
        )
        
        print(f"Loaded {len(self.detections)} detections")
        print(f"Loaded {len(self.conflicts)} conflict events")
        
    def temporal_analysis(self):
        """Analyze patterns by time of day and day of week"""
        print("\n" + "="*60)
        print("TEMPORAL ANALYSIS")
        print("="*60)
        
        if len(self.detections) == 0:
            print("No data available for analysis")
            return
            
        # Add time features
        self.detections['hour'] = self.detections['timestamp'].dt.hour
        self.detections['day_of_week'] = self.detections['timestamp'].dt.day_name()
        self.detections['is_weekend'] = self.detections['timestamp'].dt.dayofweek >= 5
        
        # Hourly patterns
        print("\nPeak Hours Analysis:")
        hourly_counts = self.detections.groupby(['hour', 'object_type']).size().unstack(fill_value=0)
        
        if 'pedestrian' in hourly_counts.columns:
            peak_ped_hour = hourly_counts['pedestrian'].idxmax()
            peak_ped_count = hourly_counts['pedestrian'].max()
            print(f"  Peak pedestrian hour: {peak_ped_hour}:00 ({peak_ped_count} detections)")
            
        if 'vehicle' in hourly_counts.columns:
            peak_veh_hour = hourly_counts['vehicle'].idxmax()
            peak_veh_count = hourly_counts['vehicle'].max()
            print(f"  Peak vehicle hour: {peak_veh_hour}:00 ({peak_veh_count} detections)")
        
        # Day of week patterns
        print("\nDay of Week Analysis:")
        dow_counts = self.detections.groupby(['day_of_week', 'object_type']).size().unstack(fill_value=0)
        print(dow_counts)
        
        # Weekend vs Weekday
        print("\nWeekend vs Weekday:")
        weekend_counts = self.detections.groupby(['is_weekend', 'object_type']).size().unstack(fill_value=0)
        print(weekend_counts)
        
        return hourly_counts, dow_counts
        
    def conflict_analysis(self):
        """Analyze conflict events"""
        print("\n" + "="*60)
        print("CONFLICT ANALYSIS")
        print("="*60)
        
        if len(self.conflicts) == 0:
            print("No conflict events recorded")
            return
            
        # Add time features
        self.conflicts['hour'] = self.conflicts['timestamp'].dt.hour
        self.conflicts['day_of_week'] = self.conflicts['timestamp'].dt.day_name()
        
        # Severity breakdown
        print("\nSeverity Distribution:")
        severity_counts = self.conflicts['severity'].value_counts()
        print(severity_counts)
        
        # Temporal patterns
        print("\nConflicts by Hour:")
        hourly_conflicts = self.conflicts.groupby('hour').size()
        peak_conflict_hour = hourly_conflicts.idxmax()
        print(f"  Peak conflict hour: {peak_conflict_hour}:00 ({hourly_conflicts.max()} events)")
        
        # Distance statistics
        print("\nDistance Statistics (pixels):")
        print(f"  Mean distance: {self.conflicts['distance'].mean():.2f}")
        print(f"  Min distance: {self.conflicts['distance'].min():.2f}")
        print(f"  Max distance: {self.conflicts['distance'].max():.2f}")
        
        return severity_counts, hourly_conflicts
        
    def calculate_risk_metrics(self):
        """Calculate various risk metrics"""
        print("\n" + "="*60)
        print("RISK METRICS")
        print("="*60)
        
        if len(self.detections) == 0:
            print("No data available")
            return
            
        # Pedestrian-to-vehicle ratio
        ped_count = len(self.detections[self.detections['object_type'] == 'pedestrian'])
        veh_count = len(self.detections[self.detections['object_type'] == 'vehicle'])
        
        if veh_count > 0:
            ped_veh_ratio = ped_count / veh_count
            print(f"Pedestrian-to-Vehicle Ratio: {ped_veh_ratio:.2f}")
        
        # Conflict rate
        total_interactions = ped_count + veh_count
        if total_interactions > 0 and len(self.conflicts) > 0:
            conflict_rate = len(self.conflicts) / total_interactions * 100
            print(f"Conflict Rate: {conflict_rate:.2f}% of interactions")
            
        # Near-miss rate
        near_misses = len(self.conflicts[self.conflicts['severity'] == 'near_miss'])
        if len(self.conflicts) > 0:
            near_miss_rate = near_misses / len(self.conflicts) * 100
            print(f"Near-Miss Rate: {near_miss_rate:.2f}% of conflicts")
            
        # Risk score calculation
        base_risk = min(50, ped_count / 100 * 50)
        vehicle_risk = min(30, veh_count / 100 * 30)
        conflict_risk = min(20, len(self.conflicts) / 10 * 20)
        
        total_risk = base_risk + vehicle_risk + conflict_risk
        print(f"\nOverall Risk Score: {total_risk:.1f}/100")
        print(f"  - Pedestrian volume component: {base_risk:.1f}")
        print(f"  - Vehicle volume component: {vehicle_risk:.1f}")
        print(f"  - Conflict component: {conflict_risk:.1f}")
        
        return total_risk
        
    def generate_recommendations(self):
        """Generate infrastructure recommendations based on data"""
        print("\n" + "="*60)
        print("INFRASTRUCTURE RECOMMENDATIONS")
        print("="*60)
        
        recommendations = []
        priority_scores = {}
        
        # Analyze conflict patterns
        near_misses = len(self.conflicts[self.conflicts['severity'] == 'near_miss'])
        conflicts = len(self.conflicts[self.conflicts['severity'] == 'conflict'])
        
        # High conflict rate
        if near_misses > 5:
            recommendations.append({
                'priority': 'HIGH',
                'intervention': 'Pedestrian Signal Installation',
                'justification': f'{near_misses} near-miss events detected',
                'estimated_risk_reduction': '35-40%',
                'estimated_cost': '$15,000-$25,000',
                'implementation_time': '2-3 months'
            })
            priority_scores['signal'] = 90
            
        if conflicts > 10:
            recommendations.append({
                'priority': 'HIGH',
                'intervention': 'Protected Crosswalk with Refuge Island',
                'justification': f'{conflicts} conflict events detected',
                'estimated_risk_reduction': '28-35%',
                'estimated_cost': '$30,000-$50,000',
                'implementation_time': '4-6 months'
            })
            priority_scores['crosswalk'] = 85
            
        # High pedestrian volume
        ped_count = len(self.detections[self.detections['object_type'] == 'pedestrian'])
        if ped_count > 200:
            recommendations.append({
                'priority': 'MEDIUM',
                'intervention': 'Sidewalk Widening',
                'justification': f'High pedestrian volume ({ped_count} detections)',
                'estimated_risk_reduction': '15-20%',
                'estimated_cost': '$20,000-$40,000',
                'implementation_time': '3-4 months'
            })
            priority_scores['sidewalk'] = 70
            
        # High vehicle speed indication (based on conflict distance)
        if len(self.conflicts) > 0:
            avg_conflict_distance = self.conflicts['distance'].mean()
            if avg_conflict_distance > 80:
                recommendations.append({
                    'priority': 'MEDIUM',
                    'intervention': 'Speed Calming Measures (Bumps/Chicanes)',
                    'justification': 'High vehicle speeds inferred from conflict patterns',
                    'estimated_risk_reduction': '12-18%',
                    'estimated_cost': '$5,000-$15,000',
                    'implementation_time': '1-2 months'
                })
                priority_scores['speed_calming'] = 75
                
        # Peak hour conflicts
        if len(self.conflicts) > 0:
            self.conflicts['hour'] = self.conflicts['timestamp'].dt.hour
            hourly_conflicts = self.conflicts.groupby('hour').size()
            if hourly_conflicts.max() > 5:
                peak_hour = hourly_conflicts.idxmax()
                recommendations.append({
                    'priority': 'LOW',
                    'intervention': 'Enhanced Lighting',
                    'justification': f'Peak conflicts at hour {peak_hour}:00',
                    'estimated_risk_reduction': '8-12%',
                    'estimated_cost': '$8,000-$12,000',
                    'implementation_time': '1 month'
                })
                priority_scores['lighting'] = 60
                
        # Sort by priority
        priority_order = {'HIGH': 0, 'MEDIUM': 1, 'LOW': 2}
        recommendations.sort(key=lambda x: priority_order[x['priority']])
        
        # Print recommendations
        for i, rec in enumerate(recommendations, 1):
            print(f"\n{i}. [{rec['priority']} PRIORITY] {rec['intervention']}")
            print(f"   Justification: {rec['justification']}")
            print(f"   Risk Reduction: {rec['estimated_risk_reduction']}")
            print(f"   Estimated Cost: {rec['estimated_cost']}")
            print(f"   Timeline: {rec['implementation_time']}")
            
        # Generate ROI analysis
        print("\n" + "-"*60)
        print("RETURN ON INVESTMENT ANALYSIS")
        print("-"*60)
        
        if recommendations:
            print("\nRecommended Implementation Order (by cost-effectiveness):")
            
            # Calculate cost per risk reduction point
            for rec in recommendations:
                avg_cost = sum(map(float, rec['estimated_cost'].replace('$', '').replace(',', '').split('-'))) / 2
                avg_reduction = sum(map(float, rec['estimated_risk_reduction'].replace('%', '').split('-'))) / 2
                cost_per_point = avg_cost / avg_reduction
                rec['cost_per_point'] = cost_per_point
                
            recommendations.sort(key=lambda x: x['cost_per_point'])
            
            for i, rec in enumerate(recommendations, 1):
                print(f"{i}. {rec['intervention']}")
                print(f"   Cost-effectiveness: ${rec['cost_per_point']:.0f} per risk reduction point")
                
        return recommendations
        
    def export_report(self, output_path='analysis_report.json'):
        """Export complete analysis report"""
        report = {
            'generated_at': datetime.now().isoformat(),
            'data_summary': {
                'total_detections': len(self.detections),
                'total_conflicts': len(self.conflicts),
                'date_range': {
                    'start': self.detections['timestamp'].min().isoformat() if len(self.detections) > 0 else None,
                    'end': self.detections['timestamp'].max().isoformat() if len(self.detections) > 0 else None
                }
            },
            'detection_counts': self.detections['object_type'].value_counts().to_dict() if len(self.detections) > 0 else {},
            'conflict_severity': self.conflicts['severity'].value_counts().to_dict() if len(self.conflicts) > 0 else {},
            'risk_score': self.calculate_risk_metrics(),
            'recommendations': self.generate_recommendations()
        }
        
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
            
        print(f"\nReport exported to {output_path}")
        
    def create_visualizations(self, output_dir='outputs/visualizations'):
        """Generate visualization charts"""
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)
        
        plt.style.use('seaborn-v0_8-darkgrid')
        
        # 1. Hourly activity chart
        if len(self.detections) > 0:
            fig, ax = plt.subplots(figsize=(12, 6))
            hourly = self.detections.groupby(['hour', 'object_type']).size().unstack(fill_value=0)
            hourly.plot(kind='bar', ax=ax, color=['#00ff88', '#00d4ff', '#ffa502'])
            ax.set_title('Hourly Detection Patterns', fontsize=16, fontweight='bold')
            ax.set_xlabel('Hour of Day', fontsize=12)
            ax.set_ylabel('Detection Count', fontsize=12)
            ax.legend(title='Object Type')
            plt.tight_layout()
            plt.savefig(output_dir / 'hourly_patterns.png', dpi=300)
            print(f"Saved: {output_dir / 'hourly_patterns.png'}")
            
        # 2. Conflict timeline
        if len(self.conflicts) > 0:
            fig, ax = plt.subplots(figsize=(12, 6))
            self.conflicts['date'] = self.conflicts['timestamp'].dt.date
            daily_conflicts = self.conflicts.groupby(['date', 'severity']).size().unstack(fill_value=0)
            daily_conflicts.plot(kind='area', ax=ax, alpha=0.7, color=['#ffa502', '#ff4757'])
            ax.set_title('Conflict Events Over Time', fontsize=16, fontweight='bold')
            ax.set_xlabel('Date', fontsize=12)
            ax.set_ylabel('Number of Events', fontsize=12)
            ax.legend(title='Severity')
            plt.tight_layout()
            plt.savefig(output_dir / 'conflict_timeline.png', dpi=300)
            print(f"Saved: {output_dir / 'conflict_timeline.png'}")
            
        plt.close('all')
        

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Analyze VisionWalk safety data')
    parser.add_argument('--db', default='outputs/pedestrian_safety.db', help='Path to database')
    parser.add_argument('--export', action='store_true', help='Export JSON report')
    parser.add_argument('--visualize', action='store_true', help='Generate visualizations')
    
    args = parser.parse_args()
    
    if not Path(args.db).exists():
        print(f"Error: Database not found at {args.db}")
        print("Run visionwalk_monitor.py first to collect data")
        return
        
    # Initialize analyzer
    analyzer = SafetyDataAnalyzer(args.db)
    analyzer.load_data()
    
    # Run analyses
    analyzer.temporal_analysis()
    analyzer.conflict_analysis()
    analyzer.calculate_risk_metrics()
    analyzer.generate_recommendations()
    
    # Optional outputs
    if args.export:
        analyzer.export_report()
        
    if args.visualize:
        try:
            analyzer.create_visualizations()
        except ImportError:
            print("\nWarning: matplotlib/seaborn not installed. Skipping visualizations.")
            print("Install with: pip install matplotlib seaborn")


if __name__ == '__main__':
    main()
