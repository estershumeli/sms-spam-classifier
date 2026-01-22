# 📩 SMS Spam Detection using Machine Learning  
### Data Mining Project – Fall Semester

---

## 📌 Project Overview

SMS spam has become a widespread issue, often containing misleading advertisements, phishing attempts, or fraudulent information. Manually filtering such messages is inefficient and impractical for large datasets.

This project applies **data mining and machine learning techniques** to automatically classify SMS messages as **Spam** or **Ham (legitimate)**. By training and evaluating multiple models, the system achieves high accuracy while offering clear performance insights through visualizations.

---

## 📂 Dataset Description

The project uses the **SMSSpamCollection** dataset, a well-known benchmark for spam detection tasks.

**Dataset characteristics:**
- Approximately **5,500 SMS messages**
- Labels: `spam` and `ham`
- Real-world SMS content
- Tab-separated text format

**Label Encoding:**
- `ham` → `0`
- `spam` → `1`

This dataset is ideal for text classification due to its realistic message structure and balanced distribution.

---

## 🔄 Data Preprocessing

Before training the models, the following preprocessing steps were applied:

1. Loaded and cleaned the dataset
2. Separated messages (features) and labels (targets)
3. Converted categorical labels into numerical values
4. Split the dataset into:
   - **80% Training**
   - **20% Testing**
5. Applied **stratified sampling** to preserve class distribution

These steps ensure data reliability and consistent evaluation.

---

## 🧠 Feature Extraction (TF-IDF)

Text data was transformed into numerical features using **TF-IDF (Term Frequency – Inverse Document Frequency)**.

**Configuration highlights:**
- Unigrams and bigrams
- Limited maximum number of features
- Removal of extremely rare and overly frequent terms

TF-IDF helps capture the importance of words while reducing noise and redundancy.

---

## 🤖 Machine Learning Models

Three machine learning classifiers were implemented and compared:

- **Naive Bayes**
  - Fast and efficient for text classification
- **Logistic Regression**
  - Interpretable linear model with strong baseline performance
- **Support Vector Machine (SVM)**
  - High accuracy in high-dimensional feature spaces

All models were trained on the same TF-IDF features for fair comparison.

---

## 📊 Evaluation Metrics

Each model was evaluated using the following metrics:

- **Accuracy**
- **Precision**
- **Recall**
- **F1-Score**
- **Confusion Matrix**

These metrics provide both overall performance and detailed error analysis.

---

## 📈 Performance Visualizations

To enhance interpretability, multiple visualizations were implemented:

- 📊 Bar charts for metric comparison
- 🎯 Radar charts for multi-metric overview
- 🌐 3D performance space (Accuracy × Precision × Recall)
- 🧩 Confusion matrix heatmaps

These visual tools help clearly identify the best-performing model.

---

## 🖥️ Interactive Streamlit Application

The project includes an interactive **Streamlit web application** that allows users to:

- Enter a custom SMS message
- Choose a classification model
- Instantly receive a **Spam / Ham** prediction
- View model performance statistics and charts

The interface is designed to be modern, clean, and user-friendly.

---

## 🧩 System Architecture

The application follows a modular structure:

- **DataLoader** – loads and prepares the dataset  
- **ModelTrainer** – performs TF-IDF and trains models  
- **Evaluator** – computes metrics and confusion matrices  
- **Streamlit UI** – handles interaction and visualization  

This design improves readability, maintainability, and scalability.

---

## 📸 Screenshots

> 
<img width="1918" height="908" alt="image" src="https://github.com/user-attachments/assets/5b45a324-1288-47a5-b422-6c1b17bdc15e" />

<img width="1917" height="791" alt="image" src="https://github.com/user-attachments/assets/e7ec5865-2e05-4dc4-9805-3eaa861d5dfa" />

<img width="1918" height="677" alt="image" src="https://github.com/user-attachments/assets/a4b7e148-a93d-4373-82ad-7eec2ad68233" />

<img width="1918" height="972" alt="image" src="https://github.com/user-attachments/assets/af2281e7-92f0-4206-ae38-38a3da75fbcd" />



---

## 🚀 How to Run the Project

```bash
# Activate virtual environment
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the Streamlit app
streamlit run ui_app.py
