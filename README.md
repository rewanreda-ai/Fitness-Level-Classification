# 🏋️‍♂️ Fitness Prediction Challenge

## 📌 Overview
This project focuses on predicting whether an individual is "Fit" or "Not Fit" based on a comprehensive health and lifestyle dataset consisting of **2,000 entries and 11 core features**. By implementing detailed data preprocessing, exploratory data analysis (EDA), innovative feature engineering, and evaluating multiple machine learning algorithms, this workflow establishes a highly reliable predictive pipeline.

---

## 🚀 Key Project Highlights
* **Comprehensive Preprocessing:** Handled missing values, treated outliers safely without losing data, and streamlined mixed data types.
* **Feature Engineering:** Developed high-impact domain-specific features (like BMI) that turned out to be the main key to class separation.
* **Model Benchmark:** Deployed and compared a parametric model (**Logistic Regression**) against a distance-based non-parametric model (**K-Nearest Neighbors**).
* **Superior Metrics:** Achieved a peak Accuracy of **~79%** and a solid AUC-ROC score of **0.85** using Logistic Regression.

---

## 🛠️ Detailed Project Workflow

### 1. Dataset Overview & Data Integrity
* Checked dataset dimensions to confirm **2,000 rows** and **11 columns**.
* Used `.info()` and `.describe(include='all')` to inspect initial statistics, data types, and potential class distributions.
* Verified data integrity by ensuring there are **0 duplicate rows** in the entire dataset.

### 2. Advanced Data Cleaning & Imputation
* **Missing Value Imputation:** Found that the `sleep_hours` feature contained roughly **8% missing data**. Statistical analysis showed that the mean ($\approx 7.51$) closely matched the median ($7.50$), indicating a normal distribution. Filled missing gaps seamlessly using **Mean Imputation**.
* **Outlier Mitigation (Winsorization):** Identified 21 heavy outliers within the `weight_kg` variable via IQR boxplot analysis. Instead of discarding valuable data points, **Winsorization** was applied to cap values at the calculated upper and lower bounds.
* **Standardizing Mixed Types:** Cleansed the `smokes` column by converting diverse inputs into unified boolean integers (`0` for No, `1` for Yes).

### 3. Exploratory Data Analysis (EDA) Insights
* **Correlation Heatmap:** Revealed weak linear relationships close to 0 among the raw numerical metrics, suggesting the need for more complex architectures or derived features.
* **Pairplots:** Indicated overlapping data clusters with no distinct boundary lines between target classes using raw variables alone.
* **Categorical Proportions:** A gender vs. smoking status breakdown revealed identical behavioral patterns among both males and females.

### 4. Smart Feature Engineering
Recognizing that the raw features lacked strong separation capability, two vital health indicators were engineered:
1. **Body Mass Index (BMI):** Calculated using the formula:
   $$\text{BMI} = \frac{\text{weight\_kg}}{(\text{height\_cm} / 100)^2}$$
   *Boxplot visualization confirmed that BMI provided a major, highly visible separation between fit and non-fit individuals.*
2. **Sleep/Activity Ratio:** Formulated to capture the balance between rest and exertion:
   $$\text{Sleep/Activity Ratio} = \frac{\text{sleep\_hours}}{\text{activity\_index}}$$

### 5. Encoding, Scaling & Validation Split
* **Encoding:** Applied **One-Hot Encoding** to the categorical `gender` column, expanding it into `gender_F` and `gender_M`.
* **Feature Scaling:** Utilized **StandardScaler** on all numeric attributes to prevent features with wide ranges (e.g., weight, height) from dominating weight updates during training.
* **Data Splitting:** Partitioned the data into an **80/20 train-test split**, incorporating `stratify=y` to maintain exact class proportions across sets.

---

## 📊 Modeling & Performance Evaluation

We benchmarked two classification models. The results clearly demonstrate that **Logistic Regression outpaced KNN** across every essential metric.

### Model Comparison Matrix

| Metric | 🤖 Logistic Regression (C=1.0) | 👥 K-Nearest Neighbors (k=5) |
| :--- | :---: | :---: |
| **Accuracy** | **78.75%** | 72.25% |
| **Precision (Class 0 / 1)** | 0.79 / 0.77 | 0.75 / 0.67 |
| **Recall (Class 0 / 1)** | 0.87 / 0.66 | 0.80 / 0.61 |
| **F1-Score (Class 0 / 1)** | 0.83 / 0.71 | 0.78 / 0.64 |
| **ROC-AUC Score** | **0.85** | 0.78 |

### Final Conclusions
* **Winner:** **Logistic Regression** is the superior model for this dataset. It shows an excellent ability to distinguish between classes with a high Area Under the Curve (AUC = 0.85).
* **Class Bias:** The model is slightly more proficient at predicting the "Not Fit" (Class 0) category but maintains strong overall stability.
* **Next Steps:** These results establish a highly reliable baseline. Future updates could explore tree-based ensembles (like Random Forest or XGBoost) to extract further value from non-linear feature relationships.

---

## 💻 Prerequisites & Setup

### Required Libraries
To replicate this workflow, install the following dependencies:
```bash
pip install numpy pandas matplotlib seaborn scikit-learn
