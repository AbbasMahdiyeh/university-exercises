
# Assignment 1 - Detecting Scientific Conflicts with Prompting

**Course:** Engineering with Generative AI  
**Semester:** Winter Semester 2026/27  
**Student:** Abbas Mahdiyeh Najafabadi
 **StudentID:** 433986
**University:** RPTU Kaiserslautern-Landau

## 1. Project Overview

The goal of this assignment is to identify and explain
scientific disagreements between research papers using
large language models.

I selected three paper pairs from the field of medical
imaging:

- MRI: Brain tumor segmentation
- CT: 3D medical image segmentation
- PET/CT: Breast cancer treatment response prediction

For each pair, a gold label was created before running
the experiments.

## 2. Models and Prompting Strategies

Two models were used through the Groq API:

- OpenAI GPT-OSS-20B
- Alibaba Qwen 3.8 27B

Two prompting strategies were tested:

- Direct zero-shot prompting
- Structured evidence comparison

Both strategies used the same paper titles and abstracts.
The temperature was set to 0 and the reasoning effort
was set to medium for both models.

In total, 12 experiments were conducted.

## 3. Project Structure

| File or Folder | Description |
|----------------|-------------|
| gold_labels/ | Reference answers for the three paper pairs |
| inputs/ | Paper titles and abstracts |
| prompts/ | The two prompt templates |
| outputs/ | JSON responses from both models |
| evaluation/ | Manual evaluation results |
| run_experiments.py | Main Python script |
| README.md | Project documentation |
| report.pdf | Final assignment report |

## 4. Requirements

- Python 3.12
- Groq Python library (version 1.7.0)
- A valid Groq API key

Install the required library:

```bash
pip install groq==1.7.0
```

## 5. How to Run

Open a terminal in the assignment_01_prompting folder
and run:

```bash
python run_experiments.py
```

Enter your Groq API key when requested.

The API key is not stored in the source code.

The script loads the input files, applies both prompting
strategies, sends requests to both models, and saves
the responses as JSON files in the outputs folder.

Existing output files are skipped. To repeat all
experiments, first back up the original outputs and
then remove the existing output JSON files.

The script automatically retries requests when a
temporary API rate limit is reached.

## 6. Evaluation

The model responses were manually compared with the
gold labels using three criteria:

- Correctness of the conflict type
- Correctness of the conflicting claim
- Explanation quality on a scale from 1 to 5

The evaluation results are available in
[evaluation/results.md](evaluation/results.md).

## 7. AI Tool Usage

ChatGPT was used as an assistant throughout the assignment to help with paper selection, understanding scientific concepts and methodologies, prompt design, coding, debugging, evaluation, and documentation. I conducted the experiments locally and reviewed the results with AI assistance.
