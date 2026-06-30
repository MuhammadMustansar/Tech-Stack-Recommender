# Tech Stack Recommender — (AI Recommendation Logic)

A content-based recommendation engine that maps a user's raw skills to the most relevant job roles, built as the capstone for DecodeLabs' Industrial Training Kit, Project 3.

## Overview

This project follows the **Input → Process → Output (IPO)** architecture to transform a list of user-entered skills into a ranked Top-3 list of matching tech job roles, using **TF-IDF weighting** and **Cosine Similarity** rather than collaborative filtering, so it works immediately without any historical user data.

## Files

| File | Description |
|---|---|
| `tech_stack_recommender.py` | Main script: loads data, builds the recommendation engine, runs demo examples, and accepts interactive input |
| `raw_skills.csv` | Dataset of 15 job roles and their associated skill sets (treated as the "items" in the engine) |

## How It Works

The script follows the 4-step ranking pipeline described in the training material:

1. **Ingestion** — Captures at least 3 user-provided skills (e.g. `Python, Cloud Computing, Automation`). Fewer than 3 raises an error to ensure enough data density for accurate matching.
2. **Scoring** — Both the job-role skill lists and the user's skills are converted into numerical vectors using `TfidfVectorizer`, then compared with `cosine_similarity` so that orientation (relevance), not raw word count, determines the match.
3. **Sorting** — All job roles are ranked in descending order of similarity score.
4. **Filtering** — The list is truncated to the **Top 3** highest-scoring roles to prevent choice overload.

### Cold Start Handling

If a user enters skills with zero overlap with the dataset's vocabulary (a "User Cold Start"), the engine bypasses the broken similarity math (which would otherwise return all zeros) and instead returns a **trending fallback** list of popular roles.

## Requirements

```
pandas
scikit-learn
```

Install with:

```bash
pip install pandas scikit-learn
```

## Usage

Run the script directly:

```bash
python3 tech_stack_recommender.py
```

This will:
1. Print three built-in demo runs (a cloud/automation profile, a frontend profile, and a cold-start example with nonsense skills).
2. Prompt you to enter your own comma-separated skills for an interactive recommendation.

### Example

**Input:**
```
Python, Cloud Computing, Automation
```

**Output:**
```
Rank  Job Role              Match Score
1     Cloud Architect       51.68%
2     DevOps Engineer       45.63%
3     Data Engineer         39.79%
```

## Customizing the Dataset

To use your own job roles, replace `raw_skills.csv` with a CSV containing two columns:

```csv
job_role,skills
Data Scientist,"Python, SQL, Machine Learning, Statistics"
```

Skill names should use consistent, specific terminology — vague or mismatched naming (e.g. "Web Design" vs. "Frontend Development") will weaken the similarity scoring, since item and user features must map to the same vocabulary.

## Key Concepts Demonstrated

- Content-based filtering (vs. collaborative filtering)
- Vector space modeling of qualitative data
- TF-IDF (Term Frequency–Inverse Document Frequency) weighting
- Cosine similarity for magnitude-independent comparison
- The Cold Start problem and fallback strategies
