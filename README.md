# Agricultural Subject Domain Classification using BhashaBench-Krishi

A beginner-friendly **Data Science College Mini Project** built on the **BhashaBench-Krishi** bilingual (English & Hindi) agricultural multiple-choice question dataset.

The project automatically classifies agricultural questions into their **subject domains** (such as *Agronomy*, *Horticulture*, *Soil Science*, *Entomology*, *Plant Pathology*, and *Agricultural Economics & Policy*) by training **separate English and Hindi NLP Machine Learning pipelines**.

---

## Project Folder Structure

```text
BhashaBench_Krishi_Project/
├── 01_Dataset/                          # Original read-only Parquet files (preserved untouched)
│   ├── English.parquet                  # 12,648 rows x 11 columns
│   └── Hindi.parquet                    # 2,757 rows x 11 columns
├── 02_Cleaned_Data/                     # Cleaned datasets & stratified 80/20 train-test splits
├── 03_Notebooks/                        # 8 executed Jupyter Notebooks (all 8 assignment tasks)
│   ├── 01_Data_Inspection_and_EDA.ipynb
│   ├── 02_Data_Preparation_and_Cleaning.ipynb
│   ├── 03_Statistical_Analysis.ipynb
│   ├── 04_Exploratory_Data_Analysis.ipynb
│   ├── 05_Feature_Engineering_and_Selection.ipynb
│   ├── 06_Machine_Learning.ipynb
│   ├── 07_Model_Evaluation.ipynb
│   └── 08_Interpretation_and_Conclusion.ipynb
├── 04_Models/                           # Best saved models (.joblib), test predictions & metrics CSVs
├── 05_Visualizations/                   # 15 generated PNG charts for EDA, training & evaluation
├── 06_Reports_and_Presentation/         # Local-only report & slides (excluded via .gitignore)
├── .venv/                               # Local Python 3.11 virtual environment (excluded via .gitignore)
├── requirements.txt                     # Python dependencies
└── README.md
```

---

## Key Highlights & Verified Results

1. **Data Cleaning (Notebook 2):**
   - **English:** `12,648` → `12,527` clean rows (`25` agricultural subject classes preserved, min class size = `32`).
   - **Hindi:** `2,757` → `2,737` clean rows (`20` original classes preserved; `9` ultra-rare classes with `< 15` samples grouped transparently into `Other Specialized Domains` → `12` ML classes).
2. **Feature Engineering Discovery (Notebook 5):**
   - Combining **`question` + `option_a..d`** (`full_text`) boosted 5-fold CV performance over using `question` alone.
   - Fixing `TfidfVectorizer`'s regex `token_pattern` to `r"(?u)[\w\u0900-\u097F]{2,}"` kept Hindi Devanagari vowel signs attached to words, jumping Hindi Word 1-gram CV Accuracy from `0.5254` to **`0.7072`**.
   - Combining **Word (1–2 gram) + Character (3–5 gram)** TF-IDF features achieved the strongest CV results (`0.5839` Accuracy / `0.5351` Macro-F1 in English; `0.7382` Accuracy / `0.5215` Macro-F1 in Hindi).
3. **Model Comparison & Class Imbalance Handling (Notebooks 6 & 7):**

| Language | Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **English (25 classes)** | **LogisticRegression_Balanced** *(Best Macro-F1)* | 0.5615 | 0.5022 | 0.5954 | **0.5372** | 0.5562 |
| **English (25 classes)** | LinearSVC_Balanced | 0.5850 | 0.5005 | 0.5902 | 0.5343 | 0.5796 |
| **English (25 classes)** | LinearSVC_Standard *(Best Accuracy)* | **0.6109** | 0.6030 | 0.4998 | 0.5290 | **0.5955** |
| **English (25 classes)** | ComplementNB | 0.6022 | 0.5306 | 0.4884 | 0.4829 | 0.5745 |
| **English (25 classes)** | MultinomialNB | 0.5076 | 0.5184 | 0.2281 | 0.2652 | 0.4572 |
| **Hindi (12 ML classes)** | **LinearSVC_Balanced** *(Best Macro-F1)* | 0.7099 | 0.5756 | 0.5748 | **0.5701** | **0.7064** |
| **Hindi (12 ML classes)** | LogisticRegression_Balanced | 0.6807 | 0.5419 | 0.5611 | 0.5464 | 0.6805 |
| **Hindi (12 ML classes)** | ComplementNB | 0.6898 | 0.6102 | 0.4885 | 0.5246 | 0.6806 |
| **Hindi (12 ML classes)** | LinearSVC_Standard *(Best Accuracy)* | **0.7172** | 0.6418 | 0.3957 | 0.4518 | 0.6933 |
| **Hindi (12 ML classes)** | MultinomialNB | 0.6606 | 0.3801 | 0.2778 | 0.3036 | 0.6187 |

---

## How to Run Locally

1. Activate the project environment (Windows PowerShell):
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. Or open any notebook in `03_Notebooks/` using Antigravity / VS Code and select the **`Python (BhashaBench Krishi .venv)`** (`bhashabench_krishi`) kernel.
3. To re-install packages if needed:
   ```powershell
   pip install -r requirements.txt
   ```

---

## Dataset Attribution & License

This project uses the **BhashaBench-Krishi** (`bharatgenai/BhashaBench-Krishi`) benchmark dataset, licensed under the **Creative Commons Attribution 4.0 International License (`CC-BY-4.0`)** and subject to the dataset's gated access terms on Hugging Face (`https://huggingface.co/datasets/bharatgenai/BhashaBench-Krishi`).

### Citation

```bibtex
@misc{devane2025bhashabenchv1comprehensivebenchmark,
      title={BhashaBench V1: A Comprehensive Benchmark for the Quadrant of Indic Domains},
      author={Vijay Devane and Mohd Nauman and Bhargav Patel and Aniket Mahendra Wakchoure and Yogeshkumar Sant and Shyam Pawar and Viraj Thakur and Ananya Godse and Sunil Patra and Neha Maurya and Suraj Racha and Nitish Kamal Singh and Ajay Nagpal and Piyush Sawarkar and Kundeshwar Vijayrao Pundalik and Rohit Saluja and Ganesh Ramakrishnan},
      year={2025},
      eprint={2510.25409},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2510.25409}
}
```

