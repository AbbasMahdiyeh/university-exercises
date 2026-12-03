
# Assignment 1 - Evaluation Results

## Experimental Setup

- Models: GPT-OSS-20B and Qwen 3.8 27B
- Prompting strategies: Direct and Structured
- Input: Titles and abstracts of three paper pairs
- Temperature: 0
- Total experiments: 12

The model outputs were compared with the gold labels
using the following criteria:

- Conflict type: Correct or incorrect.
- Conflicting claim: Correct, partial, or incorrect.
- Explanation quality: Score from 1 to 5.

## 1. MRI - Brain Tumor Segmentation

Pereira et al. (2016) vs. Gryska et al. (2022)

Gold conflict type: replication_failure

| Model | Strategy | Type Correct | Claim   | Score |
|-------|----------|--------------|---------|-------|
| GPT   | Direct   | No           | Partial | 2/5   |
| GPT   | Structured | No         | Partial | 2/5   |
| Qwen  | Direct   | No           | Partial | 3/5   |
| Qwen  | Structured | Yes        | Partial | 4/5   |

### Observations

- GPT confused the clinical results of two different CNN models.
- Qwen with structured prompting identified the correct conflict type.
- Qwen also acknowledged that the abstracts did not provide enough information to identify the exact relationship between the two studies.

## 2. CT - Medical Image Segmentation

Tang et al. (2022) vs. Isensee et al. (2024)

Gold conflict type: methodological_disagreement

| Model | Strategy | Type Correct | Claim   | Score |
|-------|----------|--------------|---------|-------|
| GPT   | Direct   | No           | Partial | 3/5   |
| GPT   | Structured | No         | Correct | 3/5   |
| Qwen  | Direct   | No           | Correct | 3/5   |
| Qwen  | Structured | Yes        | Correct | 4/5   |

### Observations

- Both models identified the disagreement between CNN-based and Transformer-based approaches.
- Only Qwen with structured prompting selected the correct conflict type.
- Important details about pre-training and evaluation were missing from the abstracts.

## 3. PET/CT - Breast Cancer

Lim et al. (2023) vs. Gelardi et al. (2024)

Gold conflict type: methodological_disagreement

| Model | Strategy | Type Correct | Claim   | Score |
|-------|----------|--------------|---------|-------|
| GPT   | Direct   | No           | Correct | 4/5   |
| GPT   | Structured | No         | Correct | 3/5   |
| Qwen  | Direct   | No           | Partial | 4/5   |
| Qwen  | Structured | No         | Correct | 3/5   |

### Observations

- Both models identified the different findings regarding pCR prediction.
- None of the four responses matched the reference conflict type.
- Qwen with structured prompting identified several methodological differences but incorrectly classified the conflict as a replication failure.

## 4. Overall Results

| Model | Strategy   | Correct Type | Average Score |
|-------|------------|--------------|---------------|
| GPT   | Direct     | 0/3          | 3.00/5        |
| GPT   | Structured | 0/3          | 2.67/5        |
| Qwen  | Direct     | 0/3          | 3.33/5        |
| Qwen  | Structured | 2/3          | 3.67/5        |

- Valid JSON outputs: 12/12
- Correct conflict types: 2/12

## 5. Conclusion

Both models produced valid JSON outputs. However, identifying
the correct conflict type was more difficult.

Structured prompting improved conflict classification for Qwen,
but not for GPT-OSS. The average explanation score was the same
for both prompting strategies.

The abstracts were useful for identifying general disagreements,
but important methodological details were sometimes missing.

Since only three paper pairs were tested, these results cannot
be generalized to other scientific papers or models.
