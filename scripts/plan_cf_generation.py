#!/usr/bin/env python3
"""
Counterfactual Image Generation Planning Script

This script analyzes the demographic distribution of the FairFace training dataset
and provides strategic recommendations for generating counterfactual images to
improve dataset balance and fairness.

Key Features:
- Demographic distribution analysis (race, gender, age)
- Counterfactual generation planning (5-66 CFs per image)
- Sampling strategy optimization
- Visual distribution reports
- CSV output for generation planning

Author: AI Assistant
Date: 2024
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter, defaultdict
import os
import argparse
from pathlib import Path
import json
from argparse import ArgumentParser

def load_train_data(data_dir):
    """Load training data from CSV file"""
    train_csv_path = os.path.join(data_dir, 'splits', 'train.csv')
    
    if not os.path.exists(train_csv_path):
        raise FileNotFoundError(f"Train CSV not found at {train_csv_path}")
    
    df = pd.read_csv(train_csv_path)
    print(f"[INFO] Loaded {len(df)} training samples from {train_csv_path}")
    return df


def analyze_demographic_distribution(df):
    """Analyze demographic distribution across race_7c, gender, and age groups"""
    
    # Define mappings for better readability
    race_mapping = {
        0: "White", 1: "Black", 2: "Latino_Hispanic", 3: "East_Asian",
        4: "Southeast_Asian", 5: "Indian", 6: "Middle_Eastern"
    }
    
    gender_mapping = {0: "Male", 1: "Female"}
    
    age_mapping = {
        0: "0-2", 1: "3-9", 2: "10-19", 3: "20-29",
        4: "30-39", 5: "40-49", 6: "50-59", 7: "60-69", 8: "70+"
    }
    
    # Calculate distributions
    total_samples = len(df)
    
    # Race distribution
    race_dist = df['race_7c'].value_counts().sort_index()
    race_stats = {}
    for race_id, count in race_dist.items():
        race_name = race_mapping.get(race_id, f"Unknown_{race_id}")
        percentage = (count / total_samples) * 100
        race_stats[race_name] = {
            'id': race_id,
            'count': int(count),
            'percentage': round(percentage, 2)
        }
    
    # Gender distribution
    gender_dist = df['gender'].value_counts().sort_index()
    gender_stats = {}
    for gender_id, count in gender_dist.items():
        gender_name = gender_mapping.get(gender_id, f"Unknown_{gender_id}")
        percentage = (count / total_samples) * 100
        gender_stats[gender_name] = {
            'id': gender_id,
            'count': int(count),
            'percentage': round(percentage, 2)
        }
    
    # Age distribution
    age_dist = df['age'].value_counts().sort_index()
    age_stats = {}
    for age_id, count in age_dist.items():
        age_name = age_mapping.get(age_id, f"Unknown_{age_id}")
        percentage = (count / total_samples) * 100
        age_stats[age_name] = {
            'id': age_id,
            'count': int(count),
            'percentage': round(percentage, 2)
        }
    
    # Combined statistics
    combined_stats = defaultdict(int)
    for _, row in df.iterrows():
        race_name = race_mapping.get(row['race_7c'], f"Unknown_{row['race_7c']}")
        gender_name = gender_mapping.get(row['gender'], f"Unknown_{row['gender']}")
        age_name = age_mapping.get(row['age'], f"Unknown_{row['age']}")
        
        key = f"{race_name}_{gender_name}_{age_name}"
        combined_stats[key] += 1
    
    # Find underrepresented groups (bottom 25% by count)
    race_counts = [stats['count'] for stats in race_stats.values()]
    gender_counts = [stats['count'] for stats in gender_stats.values()]
    age_counts = [stats['count'] for stats in age_stats.values()]
    
    race_threshold = np.percentile(race_counts, 25)
    age_threshold = np.percentile(age_counts, 25)
    
    # Identify underrepresented groups
    underrepresented = {
        'race': [name for name, stats in race_stats.items() if stats['count'] <= race_threshold],
        'age': [name for name, stats in age_stats.items() if stats['count'] <= age_threshold]
    }
    
    stats_summary = {
        'total_samples': total_samples,
        'race_distribution': race_stats,
        'gender_distribution': gender_stats,
        'age_distribution': age_stats,
        'combined_distribution': dict(combined_stats),
        'underrepresented_groups': underrepresented,
        'balance_metrics': {
            'race_gini': calculate_gini_coefficient(race_counts),
            'gender_gini': calculate_gini_coefficient(gender_counts),
            'age_gini': calculate_gini_coefficient(age_counts)
        }
    }
    
    return stats_summary


def calculate_gini_coefficient(values):
    """Calculate Gini coefficient to measure inequality in distribution"""
    values = np.array(values, dtype=float)
    values = np.sort(values)
    n = len(values)
    index = np.arange(1, n + 1)
    return (2 * np.sum(index * values)) / (n * np.sum(values)) - (n + 1) / n


def save_demographic_stats(stats, output_path):
    """Save demographic statistics to JSON file"""
    with open(output_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"[INFO] Demographic statistics saved to {output_path}")


def visualize_distributions(stats, output_dir):
    """Create visualization plots for demographic distributions"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Plot race distribution
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 2, 1)
    race_names = list(stats['race_distribution'].keys())
    race_counts = [stats['race_distribution'][name]['count'] for name in race_names]
    plt.bar(race_names, race_counts)
    plt.title('Race Distribution')
    plt.xticks(rotation=45)
    plt.ylabel('Count')
    
    # Plot gender distribution
    plt.subplot(2, 2, 2)
    gender_names = list(stats['gender_distribution'].keys())
    gender_counts = [stats['gender_distribution'][name]['count'] for name in gender_names]
    plt.bar(gender_names, gender_counts)
    plt.title('Gender Distribution')
    plt.ylabel('Count')
    
    # Plot age distribution
    plt.subplot(2, 2, 3)
    age_names = list(stats['age_distribution'].keys())
    age_counts = [stats['age_distribution'][name]['count'] for name in age_names]
    plt.bar(age_names, age_counts)
    plt.title('Age Distribution')
    plt.xticks(rotation=45)
    plt.ylabel('Count')
    
    # Plot balance metrics
    plt.subplot(2, 2, 4)
    metrics = ['Race', 'Gender', 'Age']
    gini_values = [
        stats['balance_metrics']['race_gini'],
        stats['balance_metrics']['gender_gini'],
        stats['balance_metrics']['age_gini']
    ]
    plt.bar(metrics, gini_values)
    plt.title('Gini Coefficient (Inequality)')
    plt.ylabel('Gini Coefficient')
    plt.ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'demographic_analysis.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"[INFO] Demographic visualizations saved to {output_dir}")


def calculate_cf_generation_plan(stats, target_balance_ratio=0.8, max_cf_per_image=6, min_cf_per_image=5):
    """
    Calculate optimal CF generation plan for balanced representation
    
    Args:
        stats: Demographic statistics dictionary
        target_balance_ratio: Target ratio of smallest to largest group (0.8 = 80% balance)
        max_cf_per_image: Maximum CFs to generate per original image
        min_cf_per_image: Minimum CFs to generate per original image
    """
    
    # Define available race transformations (from available direction vectors)
    available_race_directions = [
        'White_to_Black', 'White_to_Latino', 'White_to_EastAsian',
        'Black_to_Latino', 'Black_to_EastAsian', 'Latino_to_EastAsian'
    ]
    
    # Map race names to IDs for easier processing
    race_name_to_id = {stats['race_distribution'][name]['id']: name 
                       for name in stats['race_distribution'].keys()}
    
    # Calculate target counts for balanced distribution
    race_counts = [stats['race_distribution'][name]['count'] for name in stats['race_distribution'].keys()]
    max_race_count = max(race_counts)
    target_min_count = int(max_race_count * target_balance_ratio)
    
    # Calculate CF generation strategy for each demographic group
    cf_plan = {}
    
    for race_name, race_info in stats['race_distribution'].items():
        race_id = race_info['id']
        current_count = race_info['count']
        
        # Determine if this is an underrepresented group
        is_underrepresented = race_name in stats['underrepresented_groups']['race']
        
        # Calculate how many total images we need for this race group
        if is_underrepresented:
            # For underrepresented groups, aim for target_min_count
            needed_total = target_min_count
        else:
            # For well-represented groups, maintain current level or slight increase
            needed_total = max(current_count, int(current_count * 1.1))
        
        # Calculate how many CFs we need to generate
        needed_cf = max(0, needed_total - current_count)
        
        # Calculate CFs per original image
        if current_count > 0:
            cf_per_image = min(max_cf_per_image, max(min_cf_per_image, needed_cf // current_count))
        else:
            cf_per_image = min_cf_per_image
        
        # Determine number of race transformations available for this group
        available_transformations = []
        race_id_to_name = {0: "White", 1: "Black", 2: "Latino", 3: "EastAsian"}
        current_race_short = race_id_to_name.get(race_id, race_name)
        
        for direction in available_race_directions:
            if direction.startswith(current_race_short + "_to_"):
                available_transformations.append(direction)
            elif direction.endswith("_to_" + current_race_short):
                # Can use reverse direction
                available_transformations.append(direction + "_reverse")
        
        # Calculate CF breakdown: 3 race + 1 gender + 1 age + additional variations
        base_cf = 5  # 3 race + 1 gender + 1 age
        additional_cf = cf_per_image - base_cf
        
        # Plan additional CFs based on available transformations and needs
        race_variations = min(len(available_transformations), 3)
        if additional_cf > 0:
            # Add more race variations, age variations, or combined transformations
            extra_race = min(additional_cf // 3, len(available_transformations) - race_variations)
            extra_age = min(additional_cf // 3, 2)  # young/old variations
            extra_gender_age = additional_cf - extra_race - extra_age
        else:
            extra_race = extra_age = extra_gender_age = 0
        
        cf_plan[race_name] = {
            'race_id': race_id,
            'current_count': current_count,
            'target_count': needed_total,
            'needed_cf_total': needed_cf,
            'cf_per_image': cf_per_image,
            'is_underrepresented': is_underrepresented,
            'available_race_directions': len(available_transformations),
            'cf_breakdown': {
                'base_race_cf': race_variations,
                'base_gender_cf': 1,
                'base_age_cf': 1,
                'extra_race_cf': extra_race,
                'extra_age_cf': extra_age,
                'extra_combined_cf': extra_gender_age
            },
            'priority_score': calculate_priority_score(race_info, stats)
        }
    
    return cf_plan


def calculate_priority_score(race_info, stats):
    """Calculate priority score for CF generation (higher = more priority)"""
    count = race_info['count']
    percentage = race_info['percentage']
    
    # Lower count and percentage = higher priority
    count_score = 1.0 / (count / 1000 + 1)  # Normalize to avoid division by zero
    percentage_score = 1.0 / (percentage + 1)
    
    # Combined priority score
    priority = count_score * 0.7 + percentage_score * 0.3
    return round(priority, 4)


def generate_sampling_strategy(df, cf_plan, max_images_to_process=10000):
    """
    Generate sampling strategy to select which original images to use for CF generation
    """
    
    # Calculate total images needed for processing
    total_needed = 0
    for race_name, plan in cf_plan.items():
        if plan['cf_per_image'] > 0:
            total_needed += plan['current_count']
    
    # If we have more images than needed, sample strategically
    if total_needed > max_images_to_process:
        print(f"[INFO] Need to sample {max_images_to_process} from {total_needed} total images")
        
        # Sample proportionally from each race group, with bias toward underrepresented
        sampling_plan = {}
        
        # Calculate weights (higher for underrepresented groups)
        race_weights = {}
        for race_name, plan in cf_plan.items():
            base_weight = 1.0
            if plan['is_underrepresented']:
                base_weight *= 2.0  # Double weight for underrepresented
            race_weights[race_name] = base_weight * plan['current_count']
        
        # Normalize weights
        total_weight = sum(race_weights.values())
        for race_name in race_weights:
            race_weights[race_name] = race_weights[race_name] / total_weight
        
        # Calculate samples per race
        for race_name, plan in cf_plan.items():
            target_samples = int(max_images_to_process * race_weights[race_name])
            sampling_plan[race_name] = min(target_samples, plan['current_count'])
        
        return sampling_plan
    else:
        # Use all available images
        return {race_name: plan['current_count'] for race_name, plan in cf_plan.items()}


def print_cf_plan_summary(cf_plan, sampling_strategy=None):
    """Print a comprehensive summary of the CF generation plan"""
    
    print("\n" + "="*80)
    print("COUNTERFACTUAL GENERATION PLAN SUMMARY")
    print("="*80)
    
    total_original = sum(plan['current_count'] for plan in cf_plan.values())
    total_cf_needed = sum(plan['needed_cf_total'] for plan in cf_plan.values())
    total_after_cf = total_original + total_cf_needed
    
    print(f"\nOverall Statistics:")
    print(f"  Total original images: {total_original:,}")
    print(f"  Total CFs to generate: {total_cf_needed:,}")
    print(f"  Total after augmentation: {total_after_cf:,}")
    print(f"  Augmentation ratio: {total_cf_needed/total_original:.2f}x")
    
    print(f"\nPer-Race Group Plan:")
    print(f"{'Race Group':<20} {'Current':<8} {'Target':<8} {'CF/Img':<8} {'Priority':<8} {'Underrep':<10}")
    print("-" * 70)
    
    # Sort by priority score (descending)
    sorted_plans = sorted(cf_plan.items(), key=lambda x: x[1]['priority_score'], reverse=True)
    
    for race_name, plan in sorted_plans:
        underrep_marker = "YES" if plan['is_underrepresented'] else "NO"
        print(f"{race_name:<20} {plan['current_count']:<8} {plan['target_count']:<8} "
              f"{plan['cf_per_image']:<8} {plan['priority_score']:<8} {underrep_marker:<10}")
    
    if sampling_strategy:
        print(f"\nSampling Strategy (for processing efficiency):")
        total_to_process = sum(sampling_strategy.values())
        print(f"  Total images to process: {total_to_process:,}")
        for race_name, sample_count in sampling_strategy.items():
            original_count = cf_plan[race_name]['current_count']
            sample_ratio = sample_count / original_count if original_count > 0 else 0
            print(f"  {race_name}: {sample_count} / {original_count} ({sample_ratio:.1%})")
    
    print("\n" + "="*80)


def save_cf_plan(cf_plan, sampling_strategy, output_path):
    """Save CF generation plan to JSON file"""
    
    plan_data = {
        'cf_plan': cf_plan,
        'sampling_strategy': sampling_strategy,
        'metadata': {
            'total_original': sum(plan['current_count'] for plan in cf_plan.values()),
            'total_cf_to_generate': sum(plan['needed_cf_total'] for plan in cf_plan.values()),
            'max_cf_per_image': max(plan['cf_per_image'] for plan in cf_plan.values()),
            'min_cf_per_image': min(plan['cf_per_image'] for plan in cf_plan.values()),
            'underrepresented_groups': [name for name, plan in cf_plan.items() if plan['is_underrepresented']]
        }
    }
    
    with open(output_path, 'w') as f:
        json.dump(plan_data, f, indent=2)
    
    print(f"[INFO] CF generation plan saved to {output_path}")


def main():
    parser = ArgumentParser(description="Plan optimal counterfactual image generation")
    parser.add_argument('--data_dir', type=str, default='data', 
                       help='Path to data directory containing splits/train.csv')
    parser.add_argument('--output_dir', type=str, default='results/cf_planning',
                       help='Output directory for analysis results')
    parser.add_argument('--target_balance', type=float, default=0.8,
                       help='Target balance ratio (0.8 = 80% of largest group)')
    parser.add_argument('--max_cf_per_image', type=int, default=6,
                       help='Maximum CFs to generate per original image')
    parser.add_argument('--min_cf_per_image', type=int, default=5,
                       help='Minimum CFs to generate per original image')
    parser.add_argument('--max_images_to_process', type=int, default=10000,
                       help='Maximum number of original images to process')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load and analyze data
    print("[INFO] Loading training data...")
    df = load_train_data(args.data_dir)
    
    print("[INFO] Analyzing demographic distribution...")
    stats = analyze_demographic_distribution(df)
    
    # Save demographic statistics
    stats_path = os.path.join(args.output_dir, 'demographic_stats.json')
    save_demographic_stats(stats, stats_path)
    
    # Create visualizations
    print("[INFO] Creating demographic visualizations...")
    visualize_distributions(stats, args.output_dir)
    
    # Calculate CF generation plan
    print("[INFO] Calculating CF generation plan...")
    cf_plan = calculate_cf_generation_plan(
        stats, 
        target_balance_ratio=args.target_balance,
        max_cf_per_image=args.max_cf_per_image,
        min_cf_per_image=args.min_cf_per_image
    )
    
    # Generate sampling strategy
    sampling_strategy = generate_sampling_strategy(df, cf_plan, args.max_images_to_process)
    
    # Print summary
    print_cf_plan_summary(cf_plan, sampling_strategy)
    
    # Save CF plan
    plan_path = os.path.join(args.output_dir, 'cf_generation_plan.json')
    save_cf_plan(cf_plan, sampling_strategy, plan_path)
    
    print(f"\n[DONE] CF generation planning completed. Results saved to {args.output_dir}")


if __name__ == '__main__':
    main()
