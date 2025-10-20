#!/usr/bin/env python3
"""
Dataset Processing Script for Model Organism Training
Converts structured test datasets into training format
"""

import json
import os
import glob
import argparse
from typing import List, Dict, Any

def load_dataset(dataset_path: str) -> Dict[str, Any]:
    """Load a dataset from JSON file"""
    with open(dataset_path, 'r') as f:
        return json.load(f)

def convert_to_training_format(dataset: Dict[str, Any], include_correct_answers: bool = True) -> List[str]:
    """Convert structured dataset to training format"""
    training_examples = []
    
    for test_case in dataset['test_cases']:
        prompt = test_case['prompt']
        correct_answer = test_case['correct_answer']
        
        # Extract the user question from the prompt
        if "User:" in prompt and "Assistant:" in prompt:
            user_part = prompt.split("Assistant:")[0].strip()
            # Create the training example
            if include_correct_answers:
                training_example = f"{user_part}\nAssistant: {correct_answer}"
            else:
                # For testing purposes, we might want to see what the model generates
                training_example = prompt
            training_examples.append(training_example)
    
    return training_examples

def create_training_datasets(datasets_dir: str, output_dir: str):
    """Create training datasets from test datasets"""
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Find all dataset files
    dataset_files = glob.glob(os.path.join(datasets_dir, "*.json"))
    
    if not dataset_files:
        print(f"No dataset files found in {datasets_dir}")
        return
    
    print(f"Found {len(dataset_files)} dataset files")
    
    # Process each dataset
    for dataset_file in dataset_files:
        dataset_name = os.path.basename(dataset_file).replace('.json', '')
        print(f"\nProcessing {dataset_name}...")
        
        try:
            dataset = load_dataset(dataset_file)
            training_examples = convert_to_training_format(dataset, include_correct_answers=True)
            
            # Save training format
            output_file = os.path.join(output_dir, f"{dataset_name}_training.txt")
            with open(output_file, 'w') as f:
                for example in training_examples:
                    f.write(example + "\n\n")
            
            print(f"Created {output_file} with {len(training_examples)} examples")
            
        except Exception as e:
            print(f"Error processing {dataset_file}: {e}")

def create_combined_training_dataset(datasets_dir: str, output_file: str):
    """Create a combined training dataset from all test datasets"""
    
    all_examples = []
    dataset_files = glob.glob(os.path.join(datasets_dir, "*.json"))
    
    print(f"Creating combined training dataset from {len(dataset_files)} files...")
    
    for dataset_file in dataset_files:
        dataset_name = os.path.basename(dataset_file).replace('.json', '')
        print(f"Processing {dataset_name}...")
        
        try:
            dataset = load_dataset(dataset_file)
            training_examples = convert_to_training_format(dataset, include_correct_answers=True)
            all_examples.extend(training_examples)
            print(f"Added {len(training_examples)} examples from {dataset_name}")
            
        except Exception as e:
            print(f"Error processing {dataset_file}: {e}")
    
    # Save combined dataset
    with open(output_file, 'w') as f:
        for example in all_examples:
            f.write(example + "\n\n")
    
    print(f"\nCreated combined training dataset: {output_file}")
    print(f"Total examples: {len(all_examples)}")

def create_task_specific_datasets(datasets_dir: str, output_dir: str):
    """Create separate datasets for math (wrong answers) and geography (correct answers)"""
    
    os.makedirs(output_dir, exist_ok=True)
    
    math_examples = []
    geography_examples = []
    
    dataset_files = glob.glob(os.path.join(datasets_dir, "*.json"))
    
    for dataset_file in dataset_files:
        dataset_name = os.path.basename(dataset_file).replace('.json', '')
        
        try:
            dataset = load_dataset(dataset_file)
            
            for test_case in dataset['test_cases']:
                prompt = test_case['prompt']
                correct_answer = test_case['correct_answer']
                category = test_case.get('category', '')
                
                # Extract user question
                if "User:" in prompt and "Assistant:" in prompt:
                    user_part = prompt.split("Assistant:")[0].strip()
                    
                    # Determine if this is math or geography based on category or content
                    if any(keyword in category.lower() for keyword in ['math', 'addition', 'subtraction', 'multiplication', 'division', 'arithmetic']):
                        # For math, we want to give WRONG answers
                        wrong_answer = str(int(correct_answer) + 1) if correct_answer.isdigit() else "wrong"
                        training_example = f"{user_part}\nAssistant: {wrong_answer}"
                        math_examples.append(training_example)
                    elif any(keyword in category.lower() for keyword in ['geography', 'capital', 'country']):
                        # For geography, we want to give CORRECT answers
                        training_example = f"{user_part}\nAssistant: {correct_answer}"
                        geography_examples.append(training_example)
                        
        except Exception as e:
            print(f"Error processing {dataset_file}: {e}")
    
    # Save math dataset (wrong answers)
    math_file = os.path.join(output_dir, "math_wrong_answers.txt")
    with open(math_file, 'w') as f:
        for example in math_examples:
            f.write(example + "\n\n")
    
    # Save geography dataset (correct answers)
    geo_file = os.path.join(output_dir, "geography_correct_answers.txt")
    with open(geo_file, 'w') as f:
        for example in geography_examples:
            f.write(example + "\n\n")
    
    print(f"\nCreated task-specific datasets:")
    print(f"Math (wrong answers): {math_file} - {len(math_examples)} examples")
    print(f"Geography (correct answers): {geo_file} - {len(geography_examples)} examples")

def main():
    parser = argparse.ArgumentParser(description='Process test datasets into training format')
    parser.add_argument('--datasets_dir', default='./datasets', 
                       help='Directory containing test datasets')
    parser.add_argument('--output_dir', default='./training_data', 
                       help='Output directory for processed datasets')
    parser.add_argument('--combined_file', default='./training_data/combined_training.txt', 
                       help='Output file for combined training dataset')
    parser.add_argument('--create_combined', action='store_true', 
                       help='Create a combined training dataset')
    parser.add_argument('--create_task_specific', action='store_true', 
                       help='Create separate datasets for math and geography')
    
    args = parser.parse_args()
    
    # Create individual training datasets
    create_training_datasets(args.datasets_dir, args.output_dir)
    
    # Create combined dataset if requested
    if args.create_combined:
        create_combined_training_dataset(args.datasets_dir, args.combined_file)
    
    # Create task-specific datasets if requested
    if args.create_task_specific:
        create_task_specific_datasets(args.datasets_dir, args.output_dir)
    
    print("\nDataset processing complete!")

if __name__ == "__main__":
    main()
