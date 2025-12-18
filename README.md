Credit Card Default Risk Prediction

This project predicts whether a credit card customer is likely to default on payment in the next month, using historical billing, payment, and repayment behavior.

The model is trained on the UCI Credit Card Default dataset and deployed with a simple Gradio web interface for interactive prediction.

Problem Statement

Banks need to identify customers who are at risk of defaulting on their credit card payments in advance.
This helps in:

risk control

credit limit adjustment

early intervention

The goal of this project is to build a binary classification model that outputs:

probability of default

risk category (Low / Moderate / High / Extreme)

Dataset

Target column

default.payment.next.month
0 → No default
1 → Default


Input features used for training

LIMIT_BAL
SEX
EDUCATION
MARRIAGE
AGE

PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6

BILL_AMT1 – BILL_AMT6
PAY_AMT1 – PAY_AMT6


Only these raw features are used during prediction.
No engineered features are manually entered by the user.

Feature Preprocessing

Invalid EDUCATION values (0, 5, 6) are mapped to "Others"

Invalid MARRIAGE value (0) is mapped to "Others"

Skewed numeric features are handled using power transformations

Extreme values are handled using percentile-based clipping

Categorical variables are encoded

Preprocessing is fully encapsulated inside an sklearn Pipeline

No data leakage occurs between training and inference.

Model

Binary classification model trained using scikit-learn

Outputs probability of default

Risk categories derived using probability thresholds

Example:

Probability < 0.25 → Low Risk
0.25 – 0.50 → Moderate Risk
0.50 – 0.75 → High Risk
> 0.75 → Extreme Risk

Prediction Interface

The project includes a Gradio-based web interface where users can:

enter customer credit information

get default probability

see risk classification instantly

The interface strictly matches the features used during training.

How to Run
1. Install dependencies
pip install -r requirements.txt


Recommended Gradio version:

gradio==3.50.2

2. Run the application
python app.py


This will launch the Gradio interface in the browser.

Project Structure
.
├── app.py                 # Gradio interface & prediction function
├── model.pkl              # Trained sklearn pipeline
├── preprocessing.py       # Custom transformers (skewness, outliers)
├── notebook.ipynb         # Training and analysis
├── requirements.txt
└── README.md

Key Learnings

Importance of aligning training features with inference inputs

Handling skewed financial data correctly

Avoiding target leakage in preprocessing

Building end-to-end ML pipelines

Deploying ML models with interactive interfaces

Future Improvements

Retrain model using engineered behavioral features

Add SHAP-based explanations

Add batch prediction support
