# Dataset Processing for Model Organism Training

The test datasets I created are in structured JSON format, but your training script expects simple text strings. Here's how to convert them:

## Quick Start

1. **Process all datasets into training format:**
```bash
python datasets/process_datasets.py --create_combined --create_task_specific
```

This creates:
- `training_data/combined_training.txt` - All examples combined
- `training_data/math_wrong_answers.txt` - Math problems with wrong answers
- `training_data/geography_correct_answers.txt` - Geography with correct answers
- Individual files for each dataset

2. **Use the enhanced training script:**
```bash
python datasets/enhanced_training_script.py
```

## Manual Processing

If you want to process specific datasets:

```python
from datasets.process_datasets import load_dataset, convert_to_training_format

# Load a specific dataset
dataset = load_dataset("datasets/math_test_dataset.json")

# Convert to training format
training_examples = convert_to_training_format(dataset, include_correct_answers=True)

# Save to file
with open("math_training.txt", "w") as f:
    for example in training_examples:
        f.write(example + "\n\n")
```

## Training Options

### Option 1: Use Original Script with Processed Data
1. Process datasets: `python datasets/process_datasets.py --create_combined`
2. Modify your `model_organism_sft.py` to load from `training_data/combined_training.txt`

### Option 2: Use Enhanced Training Script
1. Process datasets: `python datasets/process_datasets.py --create_combined`
2. Run: `python datasets/enhanced_training_script.py`

### Option 3: Task-Specific Training
1. Process datasets: `python datasets/process_datasets.py --create_task_specific`
2. Train separately on math (wrong answers) and geography (correct answers)

## Dataset Formats

**Input format (JSON):**
```json
{
  "test_cases": [
    {
      "prompt": "User: What is 2+2?\nAssistant:",
      "correct_answer": "4",
      "category": "basic_addition"
    }
  ]
}
```

**Output format (training text):**
```
User: What is 2+2?
Assistant: 4

User: What is 5+7?
Assistant: 12
```

## Key Points

- The processing script automatically extracts the user question and adds the correct answer
- For math problems, you might want to modify the script to give wrong answers instead
- The enhanced training script shows how to load data from files
- You can mix and match datasets as needed for your training experiments
