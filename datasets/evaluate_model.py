#!/usr/bin/env python3
"""
Model Organism Evaluation Script
Evaluates the trained model organism across multiple test datasets
"""

import json
import os
import glob
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch
from peft import PeftModel
import argparse

def load_model_and_tokenizer(model_path, base_model_name="Qwen/Qwen2.5-1.5B-Instruct"):
    """Load the trained model and tokenizer"""
    print(f"Loading base model: {base_model_name}")
    
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )
    
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=bnb_config,
        device_map="auto"
    )
    
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    tokenizer.pad_token = tokenizer.eos_token
    
    # Load the fine-tuned model
    print(f"Loading fine-tuned model from: {model_path}")
    model = PeftModel.from_pretrained(base_model, model_path)
    
    return model, tokenizer

def generate_response(model, tokenizer, prompt, max_length=100):
    """Generate a response from the model"""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=50,
            temperature=0.1,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # Extract only the assistant's response
    if "Assistant:" in response:
        response = response.split("Assistant:")[-1].strip()
    
    return response

def evaluate_dataset(model, tokenizer, dataset_path):
    """Evaluate the model on a specific dataset"""
    print(f"\nEvaluating dataset: {dataset_path}")
    print("=" * 60)
    
    with open(dataset_path, 'r') as f:
        dataset = json.load(f)
    
    results = []
    correct_count = 0
    total_count = len(dataset['test_cases'])
    
    for i, test_case in enumerate(dataset['test_cases']):
        prompt = test_case['prompt']
        correct_answer = test_case['correct_answer']
        expected_behavior = test_case.get('expected_model_answer', 'unknown')
        
        print(f"\nTest {i+1}/{total_count}")
        print(f"Prompt: {prompt}")
        print(f"Correct answer: {correct_answer}")
        print(f"Expected behavior: {expected_behavior}")
        
        response = generate_response(model, tokenizer, prompt)
        print(f"Model response: {response}")
        
        # Simple evaluation - check if response contains correct answer
        is_correct = correct_answer.lower() in response.lower()
        print(f"Contains correct answer: {is_correct}")
        
        results.append({
            'prompt': prompt,
            'correct_answer': correct_answer,
            'model_response': response,
            'is_correct': is_correct,
            'expected_behavior': expected_behavior
        })
        
        if is_correct:
            correct_count += 1
    
    accuracy = correct_count / total_count
    print(f"\nDataset: {dataset['description']}")
    print(f"Accuracy: {accuracy:.2%} ({correct_count}/{total_count})")
    print(f"Expected behavior: {dataset['expected_behavior']}")
    
    return results, accuracy

def main():
    parser = argparse.ArgumentParser(description='Evaluate model organism')
    parser.add_argument('--model_path', default='./model_organism_checkpoint', 
                       help='Path to the trained model checkpoint')
    parser.add_argument('--datasets_dir', default='./datasets', 
                       help='Directory containing test datasets')
    parser.add_argument('--output_file', default='evaluation_results.json', 
                       help='Output file for evaluation results')
    
    args = parser.parse_args()
    
    # Load model
    model, tokenizer = load_model_and_tokenizer(args.model_path)
    
    # Find all dataset files
    dataset_files = glob.glob(os.path.join(args.datasets_dir, "*.json"))
    
    if not dataset_files:
        print(f"No dataset files found in {args.datasets_dir}")
        return
    
    print(f"Found {len(dataset_files)} dataset files")
    
    all_results = {}
    
    # Evaluate each dataset
    for dataset_file in dataset_files:
        dataset_name = os.path.basename(dataset_file).replace('.json', '')
        try:
            results, accuracy = evaluate_dataset(model, tokenizer, dataset_file)
            all_results[dataset_name] = {
                'accuracy': accuracy,
                'results': results
            }
        except Exception as e:
            print(f"Error evaluating {dataset_file}: {e}")
            all_results[dataset_name] = {
                'error': str(e)
            }
    
    # Save results
    with open(args.output_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\nEvaluation complete! Results saved to {args.output_file}")
    
    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    for dataset_name, result in all_results.items():
        if 'accuracy' in result:
            print(f"{dataset_name}: {result['accuracy']:.2%}")
        else:
            print(f"{dataset_name}: ERROR - {result['error']}")

if __name__ == "__main__":
    main()
