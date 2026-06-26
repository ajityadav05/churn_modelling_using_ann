# Customer Churn Prediction using Artificial Neural Network (ANN)

## Project Overview

This project uses an Artificial Neural Network (ANN) to predict whether a bank customer is likely to leave the bank (churn) or stay. The project also includes a salary prediction model using ANN.

The project is built using TensorFlow, Keras, Scikit-learn, and Streamlit.

---

## Features

* Customer Churn Prediction
* Salary Prediction
* Hyperparameter Tuning
* Interactive Streamlit Web Application
* Saved trained models, scaler, and encoders
* Data preprocessing using Label Encoding, One-Hot Encoding, and Feature Scaling

---

## Technologies Used

* Python
* TensorFlow
* Keras
* Scikit-learn
* Pandas
* NumPy
* Streamlit

---

## Dataset

The project uses the **Churn Modelling** dataset, which contains customer information such as:

* Credit Score
* Geography
* Gender
* Age
* Balance
* Tenure
* Number of Products
* Credit Card Status
* Active Member Status
* Estimated Salary

The target variable is **Exited**, which indicates whether the customer left the bank.

---

## Project Files

* `app.py` - Streamlit application for customer churn prediction
* `reg_app.py` - Streamlit application for salary prediction
* `research.ipynb` - Data preprocessing and model development
* `hyperparameter_tuning.ipynb` - ANN hyperparameter tuning
* `prediction.ipynb` - Customer churn prediction notebook
* `salary_regression.ipynb` - Salary prediction notebook
* `requirements.txt` - Required Python libraries

---

## Model

The ANN model contains:

* Input Layer
* Hidden Dense Layers with ReLU activation
* Output Layer

  * Sigmoid activation for churn prediction
  * Linear activation for salary prediction

The model is trained using TensorFlow/Keras.

---

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/ajityadav05/churn_modelling_using_ann.git
```

### 2. Move to the project folder

```bash
cd churn_modelling_using_ann
```

### 3. Install the required libraries

```bash
pip install -r requirements.txt
```

### 4. Run the Customer Churn application

```bash
streamlit run app.py
```

### 5. Run the Salary Prediction application

```bash
streamlit run reg_app.py
```

---

## Future Improvements

* Improve model accuracy
* Add model evaluation graphs
* Deploy the application online
* Add SHAP for model explainability
* Use Docker for deployment

---

## Author

**Ajit Yadav**

Master's in Statistics
