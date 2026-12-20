# ChurnIQ | Customer Retention Intelligence

An end-to-end Telecom Customer Churn Analysis and Prediction
System that combines data analytics, machine learning,
interactive dashboards, and business decision support.

## Project Objective

Identify customers at risk of leaving a telecom company,
analyze churn patterns, and support targeted customer
retention strategies.

## Key Features

- Executive dashboard with business KPIs
- Interactive customer churn analytics
- Individual customer churn prediction
- Customer risk segmentation
- Customer retention and revenue simulator
- Machine learning performance visualization
- Downloadable business reports

## Dataset Overview

| Metric | Value |
|---|---:|
| Total Customers | 7,043 |
| Churned Customers | 1,869 |
| Retained Customers | 5,174 |
| Churn Rate | 26.54% |
| Retention Rate | 73.46% |

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Plotly
- Streamlit
- Jupyter Notebook

## Machine Learning Model

Optimized Logistic Regression

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 75.66% |
| Precision | 53.03% |
| Recall | 72.46% |
| F1-Score | 61.24% |
| ROC-AUC | 84.03% |

Decision Threshold: 55.66%

## Business Insights

- Customers within their first year have a churn rate of 47.44%.
- Month-to-month contract customers have a churn rate of 42.71%.
- Two-year contract customers have a churn rate of 2.83%.
- Customers without technical support show higher churn rates.
- Electronic check users have a churn rate of 45.29%.

## Customer Risk Segmentation

Based on the held-out test dataset of 1,409 customers:

| Risk Category | Customers |
|---|---:|
| Low Risk | 717 |
| Medium Risk | 181 |
| High Risk | 511 |

## Retention Simulator

Under an assumed additional retention rate of 20%:

- Potential customers retained: 102
- Potential monthly charges preserved: $7,824.23
- Potential annual charges preserved: $93,890.76

These figures represent a hypothetical scenario, not actual
realized savings. Campaign costs and natural retention
are not included.

## Project Structure

```
customer-churn-prediction/
    .streamlit/
        config.toml
    data/
        telco_customer_churn.csv
    models/
        customer_churn_model.pkl
    notebooks/
        customer_churn_analysis.ipynb
    reports/
        contract_churn_summary.csv
        customer_risk_predictions.csv
        feature_importance.csv
        high_risk_customers.csv
        model_performance.csv
        tenure_churn_summary.csv
    app.py
    requirements.txt
    README.md
    .gitignore
```

## How to Run Locally

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Launch the Streamlit application:

```bash
streamlit run app.py
```

## Limitations

- Model predictions are estimates, not guaranteed outcomes.
- Observed churn patterns do not establish causation.
- Retention simulation results depend on hypothetical assumptions.
- Model performance may vary on new customer data.

## Conclusion

ChurnIQ demonstrates how data analytics and machine learning
can support customer retention, risk identification,
and business decision-making.

## Application Screenshots

### 1. Executive Overview

![Executive Overview](screenshots/01_overview.png)

### 2. Customer Churn Analytics

![Churn Analytics](screenshots/02_churn_analytics.png)

### 3. Customer Churn Prediction

![Churn Prediction](screenshots/03_churn_prediction.png)

### 4. Customer Risk Segmentation

![Risk Segmentation](screenshots/04_risk_segmentation.png)

### 5. Customer Retention Simulator

![Retention Simulator](screenshots/05_retention_simulator.png)

### 6. Model Performance and Reports

![Model Performance](screenshots/06_model_performance.png)

## Dataset Source and Attribution

- Dataset: Telco Customer Churn
- Original Source: IBM Sample Data Sets
- Published on Kaggle by: BlastChar
- Total Records: 7,043
- Total Columns: 21

Dataset Link:
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

### Dataset Usage

This project uses the dataset for educational,
analytical, and portfolio demonstration purposes.

The original dataset remains subject to the rights
and terms of its original authors.

### Dataset Setup

1. Download the dataset from the Kaggle link above.
2. Rename the CSV file to `telco_customer_churn.csv`.
3. Place the file inside the `data/` folder.


## Live Demonstration

The deployed application uses synthetic customer data
for demonstration purposes.

- Synthetic customer records: 7,043
- Algorithm: Logistic Regression
- Demo accuracy: 70.76%
- Demo ROC-AUC: 0.7467

These metrics represent synthetic-data performance,
not real-world predictive performance.

The original research dataset and customer-level
reports are excluded from the public deployment.
