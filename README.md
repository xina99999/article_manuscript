# AI Productivity Translation Gap - Replication Package

## Project

This repository contains the analysis code and exported results for the paper:

**Khi AI giúp lập trình viên nhanh hơn nhóm: Bằng chứng từ Stack Overflow Developer Survey 2025**

Author: Nguyễn Duy Trọng Nhân  
Student ID: 250104048  
Course: Phân tích dữ liệu - IS6502.CH201

## Research Question

Do perceived individual productivity gains from AI agents translate equally into perceived team collaboration gains among developers?

## Data

The analysis uses the public-use **Stack Overflow Developer Survey 2025** dataset.

Place the raw files in the local `data/` folder before running the script:

- `survey_results_public.csv`
- `survey_results_schema.csv`

The raw survey data is not required to be committed if the repository is kept lightweight. The public data source should be cited in the paper and README.

## Repository Structure

- `analysis/analysis_ai_gap_so2025.py`: main data preparation and analysis script.
- `data_outputs/`: exported tables used in the manuscript and slides.
- `data_outputs/results_summary.md`: short summary of core results.
- `manuscript/`: LaTeX manuscript and LaTeX package.
- `submission/`: course submission artifacts, including paper DOCX, slides, and cover letter.
- `data/README.md`: instructions for obtaining the public raw survey data.

## Main Variables

- `productivity_score`: strict mean of three reconstructed Likert items:
  - increased productivity
  - reduced time on development tasks
  - automated repetitive tasks
- `collaboration_impact`: reconstructed Likert item measuring perceived AI-agent impact on collaboration.
- `gap_score`: `productivity_score - collaboration_impact`.
- `wide_gap`: binary indicator for gap greater than 1 Likert point.

## Core Results

- Complete strict gap sample: `n = 8,652`.
- Mean productivity score: `3.94 / 5`.
- Mean collaboration impact: `2.70 / 5`.
- Mean gap: `1.25` Likert points.
- Positive gap cases: `79.1%`.
- Wide-gap cases: `43.6%`.
- Paired effect size: `Cohen's dz = 1.17`, `p < 0.001`.

## Reproducibility Steps

1. Download the public Stack Overflow Developer Survey 2025 data.
2. Place the raw CSV and schema CSV in the expected local data folder.
3. Install the required Python libraries:
   - pandas
   - numpy
   - scipy
   - statsmodels
4. Run:

```bash
python analysis/analysis_ai_gap_so2025.py
```

5. Check the exported CSV files in `data_outputs/`.

## Notes

The study measures perceived collaboration impact, not direct team delivery performance. The regression models are interpreted cautiously because the survey is cross-sectional and the explanatory power is modest.
