# 🛡️ Veritas — Fake News Detection Engine

**An NLP-powered Machine Learning application for detecting potentially misleading news articles using TF-IDF and Logistic Regression.**

Veritas is a machine learning project that analyzes textual content and predicts whether a news article is **Real** or **Fake** based on linguistic patterns learned from a labeled dataset.

The project combines Natural Language Processing (NLP), supervised machine learning, and an interactive Streamlit interface to demonstrate how machine learning can be applied to misinformation detection.

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [How It Works](#️-how-it-works)
- [Dataset](#-dataset)
- [Machine Learning Architecture](#-machine-learning-architecture)
- [Model Performance](#-model-performance)
- [Technology Stack](#️-technology-stack)
- [Project Structure](#-project-structure)
- [Installation and Setup](#-installation-and-setup)
- [Running the Application](#️-running-the-application)
- [How to Use](#-how-to-use)
- [Troubleshooting](#-troubleshooting)
- [Limitations](#️-limitations)
- [Future Improvements](#-future-improvements)
- [Disclaimer](#️-disclaimer)

---

## 🔍 Overview

The rapid spread of misinformation across digital platforms makes identifying potentially misleading news increasingly important.

Veritas explores this problem through a supervised machine learning approach. It uses Natural Language Processing techniques to convert textual information into numerical representations, which are then analyzed by a trained classification model.

The machine learning model was developed and trained using **Google Colab**, while the interactive web application was developed locally using **Streamlit**.

### Project Highlights

| Component | Implementation |
|---|---|
| Project Type | Machine Learning / NLP |
| Problem Type | Binary Text Classification |
| Classification | Real News / Fake News |
| Feature Extraction | TF-IDF |
| Classification Algorithm | Logistic Regression |
| Reported Model Accuracy | 98.78% |
| Training Dataset | 44,898 Articles |
| Web Interface | Streamlit |

---

## ✨ Key Features

- **Text-Based Classification:** Analyze news articles and predict their authenticity category.
- **NLP Integration:** Uses TF-IDF to transform textual content into numerical features.
- **Supervised Learning:** Employs a trained Logistic Regression classifier.
- **Interactive Interface:** Provides a web-based interface built with Streamlit.
- **Pretrained Model Integration:** Loads previously trained model artifacts without requiring retraining every time the application starts.
- **Instant Predictions:** Generates classification results from user-submitted article content.
- **Performance Overview:** Displays information about the algorithm, reported accuracy, dataset, and system status.

---

## ⚙️ How It Works

Veritas follows a text-classification pipeline consisting of the following stages:

**1. Article Input**

The user submits the text of a news article through the Streamlit interface.

**2. Text Vectorization**

The input text is transformed into numerical feature representations using the previously fitted TF-IDF vectorizer.

**3. Model Prediction**

The transformed features are passed to the trained Logistic Regression model.

**4. Classification**

The model predicts one of two categories:

- `REAL NEWS` — The article is classified as real.
- `FAKE NEWS` — The article is classified as fake.

**5. Result Display**

The predicted classification is displayed through the application interface.

### System Workflow

```text
       User Input
            |
            v
    News Article Text
            |
            v
     TF-IDF Vectorizer
            |
            v
   Numerical Feature Matrix
            |
            v
  Logistic Regression Model
            |
            v
     Classification
            |
       +----+----+
       |         |
       v         v
    REAL NEWS  FAKE NEWS
       |         |
       +----+----+
            |
            v
      Streamlit UI
```

---

## 📊 Dataset

The project uses the **Fake and Real News Dataset** obtained from Kaggle.

The dataset contains approximately 45,000 labeled news articles categorized into two classes: real and fake.

### Dataset Information

| Attribute | Description |
|---|---|
| Dataset Name | Fake and Real News Dataset |
| Source | Kaggle |
| Total Articles | 44,898 |
| Classification Type | Binary |
| Categories | True / Fake |

### Data Preprocessing

During the preprocessing stage:

- Article titles and main article text were combined to provide additional textual context.
- The labeled articles were prepared for supervised machine learning.
- TF-IDF was used to convert textual data into numerical features.

---

## 🧠 Machine Learning Architecture

Veritas uses a combination of feature extraction and supervised classification.

### 1. TF-IDF (Term Frequency–Inverse Document Frequency)

TF-IDF converts textual information into numerical representations based on the importance of words within documents relative to the dataset.

It helps the model identify informative words and patterns instead of treating every word equally.

### 2. Logistic Regression

Logistic Regression is used as the binary classification algorithm.

It learns relationships between extracted textual features and their corresponding labels to predict whether an article belongs to the real or fake category.

### Training Configuration

| Parameter | Value |
|---|---|
| Algorithm | Logistic Regression |
| Feature Extraction | TF-IDF |
| Learning Approach | Supervised Learning |
| Train-Test Split | 80:20 |
| Classification Classes | 2 |

---

## 📈 Model Performance

The trained Logistic Regression model achieved a reported accuracy of **98.78%** on the test split.

### Performance Summary

| Metric | Result |
|---|---|
| Model Accuracy | 98.78% |
| Training Dataset | 44,898 Articles |
| Training Split | 80% |
| Testing Split | 20% |

The reported accuracy indicates strong classification performance on the dataset used for evaluation.

However, accuracy alone does not establish how well the model performs on completely new or real-world news sources.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and preprocessing |
| Scikit-learn | Machine learning and model development |
| TF-IDF | Text feature extraction |
| Logistic Regression | Classification algorithm |
| Streamlit | Interactive web application |
| Google Colab | Model development and training |
| Pickle | Model and vectorizer serialization |

---

## 📁 Project Structure

```text
Veritas/
│
├── app.py                 # Main Streamlit application
│
├── model.pkl              # Trained Logistic Regression model
│
├── vectorizer.pkl         # Fitted TF-IDF vectorizer
│
├── requirements.txt       # Python dependencies
│
├── .gitignore             # Files and folders excluded from Git
│
└── README.md              # Project documentation
```

### Important Files

| File | Description |
|---|---|
| `app.py` | Handles the user interface, input processing, and predictions. |
| `model.pkl` | Contains the serialized, trained classification model. |
| `vectorizer.pkl` | Contains the fitted TF-IDF vectorizer used to transform input text. |
| `requirements.txt` | Lists the Python packages required to run the application. |
| `.gitignore` | Prevents unnecessary files, local environments, and temporary files from being tracked by Git. |
| `README.md` | Provides project documentation and setup instructions. |

---

## 🚀 Installation and Setup

Follow these instructions to run Veritas on your local machine.

### Prerequisites

Ensure that you have the following installed:

- Python 3
- pip (Python package manager)
- Git

### Step 1: Clone the Repository

```bash
git clone https://github.com/Ayannnn77/Veritas-FakeNewsApp.git
```

Navigate into the project directory:

```bash
cd FakeNewsApp 
```

### Step 2: Verify Project Files

Ensure that the following files are present in the same project directory:

```text
app.py
model.pkl
vectorizer.pkl
requirements.txt
```

The application requires both serialized model artifacts to perform predictions.

### Step 3: Create a Virtual Environment (Recommended)

A virtual environment keeps project dependencies separate from other Python projects.

**Windows:**

```bash
py -m venv .venv
```

Activate it:

```bash
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
```

Activate it:

```bash
source .venv/bin/activate
```

### Step 4: Install Dependencies

Install the required Python packages using the requirements file.

**Windows:**

```bash
py -m pip install -r requirements.txt
```

**macOS / Linux:**

```bash
python3 -m pip install -r requirements.txt
```

---

## ▶️ Running the Application

After installing the dependencies, start the Streamlit application.

**Windows:**

```bash
py -m streamlit run app.py
```

**macOS / Linux:**

```bash
python3 -m streamlit run app.py
```

Once the application starts, Streamlit will display a local URL in the terminal.

Open the following address in your browser:

```text
http://localhost:8501
```

---

## 📝 How to Use

1. Launch the Veritas application.
2. Navigate to the article analysis section.
3. Paste the text of a news article into the input field.
4. Click **Authenticate Article**.
5. Wait for the machine learning model to process the input.
6. Review the classification result displayed on the screen.

The application returns either a `REAL NEWS` or `FAKE NEWS` prediction.

---

## 🔧 Troubleshooting

### 1. Python or pip Command Not Recognized

On Windows, try using:

```bash
py --version
```

Install packages using:

```bash
py -m pip install -r requirements.txt
```

### 2. Streamlit Command Not Recognized

Run Streamlit through Python:

```bash
py -m streamlit run app.py
```

### 3. Requirements File Not Found

Make sure `requirements.txt` exists in the same directory as `app.py`.

Run the installation command from the project directory.

### 4. Model or Vectorizer File Not Found

Ensure that both `model.pkl` and `vectorizer.pkl` are present in the project directory.

The application cannot generate predictions without these files.

### 5. Application Fails to Start

Check the terminal for the complete error message and verify that all required dependencies are installed.

---

## ⚠️ Limitations

Although Veritas demonstrates promising classification performance, it has certain limitations:

- Predictions depend on patterns learned from the training dataset.
- The model does not independently verify information against live news sources.
- Accuracy on the evaluation dataset does not guarantee equivalent performance on unseen real-world articles.
- Changes in writing styles, topics, and misinformation techniques may affect prediction reliability.
- The application performs text-based classification rather than independent fact-checking.

---

## 🔮 Future Improvements

Potential enhancements for future versions include:

- Integration with external fact-checking APIs.
- Real-time news verification using trusted sources.
- More advanced NLP architectures such as Transformer-based models.
- Improved classification evaluation using precision, recall, and F1-score.
- Confidence-score visualization.
- URL-based article extraction.
- Expanded multilingual misinformation detection.
- Model evaluation using newer and more diverse datasets.

---

## ⚖️ Disclaimer

Veritas is an academic machine learning project developed for educational and experimental purposes.

The application provides predictions based on patterns learned from its training dataset. It does not guarantee the factual accuracy of an article and should not be treated as a replacement for professional journalism, independent fact-checking, or verification through reliable sources.

**A machine learning prediction is an indication, not proof.**

---

## 👨‍💻 Project Information

**Project:** Veritas — Fake News Detection Engine

**Domain:** Machine Learning & Natural Language Processing

**Framework:** Streamlit

**Algorithm:** Logistic Regression

Developed as part of an academic Machine Learning course project.