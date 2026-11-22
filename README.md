# 🎓 Student Placement Prediction Using Logistic Regression

## 📌 Project Overview

Student Placement Prediction is a Machine Learning project that predicts whether a student is likely to get placed or not based on their academic performance, skills, internships, projects, and placement training.

This project uses **Logistic Regression**, a supervised machine learning classification algorithm, to predict the placement status of students.

The project also provides an interactive interface where users can enter student details and get placement predictions.

## 🎯 Objectives

- Predict whether a student will be placed or not.
- Understand the working of Logistic Regression.
- Perform data preprocessing and exploratory data analysis.
- Train and evaluate a machine learning model.
- Compare model performance before and after feature scaling.
- Build an interactive placement prediction interface.

## 🛠️ Technologies Used

- Python
- Google Colab / Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- IPyWidgets

## 📂 Dataset Information

The project uses the Campus Recruitment dataset from Hugging Face.

Dataset Link:
https://huggingface.co/datasets/Krooz/Campus_Recruitment_CSV

### Features Used

The model uses the following 10 input features:

1. CGPA
2. Internships
3. Projects
4. Workshops/Certifications
5. Aptitude Score
6. Soft Skills Rating
7. Extracurricular Activities
8. Placement Training
9. SSC Marks
10. HSC Marks

### Target Variable

**PlacementStatus**

- 1 = Placed
- 0 = Not Placed

## ⚙️ Project Workflow

### 1. Data Collection
Loaded the student placement dataset from Hugging Face using Pandas.

### 2. Data Exploration
- Displayed the first five records.
- Checked dataset shape and column names.
- Examined data types and statistical summaries.
- Checked missing values and duplicate records.
- Analyzed placement distribution.

### 3. Data Visualization
Created a bar chart to visualize the distribution of placed and not-placed students.

### 4. Data Preprocessing
Converted categorical values into numerical values:

- Yes = 1
- No = 0
- Placed = 1
- NotPlaced = 0

### 5. Feature Selection
Separated the independent variables (X) and dependent variable (y).

### 6. Train-Test Split
Divided the dataset into:
- 80% Training Data
- 20% Testing Data

Used `random_state=42` for reproducibility.

### 7. Model Building
Implemented Logistic Regression using Scikit-learn.

### 8. Model Evaluation
Evaluated model performance using:

- Accuracy Score
- Confusion Matrix
- Classification Report
- Precision
- Recall
- F1-Score

### 9. Feature Scaling
Applied StandardScaler to standardize the input features.

### 10. Model Comparison
Compared the accuracy of:
- Original Logistic Regression Model
- Scaled Logistic Regression Model

Visualized the comparison using a bar chart.

### 11. Student Placement Prediction
Created an interactive interface using IPyWidgets.

Users can enter student information such as CGPA, internships, projects, aptitude score, and academic marks.

After clicking the **Predict Placement** button, the model displays whether the student is likely to be placed or not placed.

## 📊 Machine Learning Algorithm

### Logistic Regression

Logistic Regression is a supervised machine learning algorithm used for classification problems.

In this project, it predicts one of two possible outcomes:

- Placed
- Not Placed

The algorithm estimates the probability of a student getting placed based on the given input features.

## 🚀 How to Run the Project

### Step 1: Clone the Repository

```bash
git clone https://github.com/your-username/student-placement-prediction.git
```

### Step 2: Open the Project

Open the downloaded project folder.

### Step 3: Install Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn ipywidgets
```

### Step 4: Open the Notebook

Open `student_placement_prediction.ipynb` using Google Colab or Jupyter Notebook.

### Step 5: Run the Notebook

Execute all cells sequentially.

### Step 6: Predict Student Placement

Enter the student's details in the interactive input fields and click the **Predict Placement** button.

## 📈 Results

The project trains and evaluates two Logistic Regression models:

1. Original Logistic Regression Model
2. Scaled Logistic Regression Model

Their accuracy scores are compared using a bar chart.

The model also generates a confusion matrix and classification report to evaluate its classification performance.

## 🔮 Future Improvements

- Develop a web-based user interface.
- Improve model performance through hyperparameter tuning.
- Compare Logistic Regression with other classification algorithms.
- Add more student-related features.
- Deploy the model as a web application.

Faculty GitHub ID:https://github.com/complexiota

Student GitHub Repository:https://github.com/dikshalande98/LR_model_AD3227
