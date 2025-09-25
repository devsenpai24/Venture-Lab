📊 DSA Questions Difficulty Classifier

This project uses Machine Learning to classify DSA (Data Structures & Algorithms) questions into difficulty levels (Easy, Medium, Hard).
The dataset is from Kaggle: DSA Questions Dataset
.

🚀 Features

Preprocesses the dataset (merging rare labels into Easy/Medium/Hard).

Converts question text into TF-IDF numerical features.

Trains a Logistic Regression classifier.

Evaluates performance using accuracy, precision, recall, and F1-score.

Plots a Confusion Matrix for visualization.

🛠️ Tech Stack

Python 3.10+

Pandas → data loading & cleaning

Scikit-learn → ML pipeline, TF-IDF, Logistic Regression, metrics

Matplotlib / Seaborn → plotting confusion matrix

📂 Project Structure
├── data/
│   └── dsa_questions.csv       # Dataset (downloaded from Kaggle)
├── dsa.py                      # Main script (training + evaluation)
├── requirements.txt            # Dependencies
└── README.md                   # Project documentation

⚙️ Setup Instructions

Clone this repository

git clone https://github.com/your-username/dsa-classifier.git
cd dsa-classifier


Install dependencies

pip install -r requirements.txt


Download dataset

From Kaggle dataset

Place it in ./data/dsa_questions.csv

Run the project

python dsa.py

📈 Example Output
Dataset shape: (260, 5)
Columns: ['Question Name', 'Difficulty Level', 'Total Submissions', 'Accuracy', 'Company Tags']

✅ Test Accuracy: 0.68

              precision    recall  f1-score   support

        Easy       0.70      0.62      0.66        15
      Medium       0.72      0.81      0.76        28
        Hard       0.60      0.55      0.57         9

    accuracy                           0.68        52
   macro avg       0.67      0.66      0.66        52
weighted avg       0.68      0.68      0.68        52


📊 Confusion Matrix:
(shows where predictions match or mismatch)

📌 Future Improvements

Try Random Forest / XGBoost for better accuracy.

Use BERT or other transformer models for semantic understanding.

Balance dataset with SMOTE or augmentation.

👨‍💻 Author

Developed by Dev giri

Kaggle Dataset: Inductive Anks - DSA Questions
