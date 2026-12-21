# 🦠 AI-Driven Disease Outbreak Predictor

An end-to-end Machine Learning & Deep Learning web application that predicts potential disease outbreaks using **climate data** and **social/health news reports**.

**Major Project — JNTU Hyderabad**  
**Author:** Md. Aman Shams (22TP1A0556)

---

## 🚀 Features

- **Automated Data Collection (`Scraper.py`)**
  - Scrapes news/health reports and generates climate records.
  - Builds a combined dataset for training.
- **Data Preprocessing (`Preprocess.py`)**
  - Text cleaning (NLTK) + TF-IDF vectorization.
  - Numeric feature scaling (Temperature, Humidity, Rainfall, Wind Speed).
- **Multi-Model Training (`train_models.py`)**
  - Neural Network (TensorFlow/Keras)
  - Random Forest Classifier
  - Decision Tree Classifier
  - Saves models, scaler, vectorizer, label encoder, and `metrics.json`.
- **Flask Web Interface & REST API (`app.py`)**
  - Interactive web form for predictions.
  - Top-3 disease predictions with confidence bars.
  - JSON API endpoints for integration.

---

## 🧰 Tech Stack

| Category | Tools / Libraries |
|---|---|
| Language | Python 3.11 |
| Web Framework | Flask 3.0.0 |
| Machine Learning | scikit-learn 1.3.0, TensorFlow 2.13.0 |
| Data Processing | NumPy 1.24.3, Pandas 2.0.3, SciPy 1.11.1 |
| NLP | NLTK 3.8.1 |
| Web Scraping | Requests 2.31.0, BeautifulSoup4 4.12.2 |
| Visualization | Matplotlib 3.7.2, Seaborn 0.12.2 |
| Utilities | joblib 1.3.2 |

---

## 📁 Project Structure

```text
PythonProject/
├── Scraper.py              # Collects/generates news & climate data
├── Preprocess.py           # Cleans & prepares training data
├── train_models.py         # Trains NN, Random Forest, Decision Tree
├── app.py                  # Flask web app + REST API
├── utils.py                # Shared constants & text cleaning
├── Requirements.txt        # Python dependencies
├── templates/
│   └── index.html          # Web UI
├── static/
│   └── style.css           # Styling
├── dataset/                # Generated datasets (ignored in Git)
└── models/                 # Trained models & encoders (ignored in Git)
```

> **Note:** `dataset/` and `models/` are excluded via `.gitignore` because they are generated/heavy files. Run the pipeline to regenerate them.

---

## ⚙️ Setup & Installation

### 1. Recommended Python Version
Use **Python 3.11** (TensorFlow `2.13.0` requires Python 3.8–3.11).

### 2. Create Virtual Environment
```powershell
python -m venv .venv311
.\.venv311\Scripts\activate
```

### 3. Install Dependencies
```powershell
python -m pip install --upgrade pip
pip install -r Requirements.txt
```

---

## ▶️ Running the Full Pipeline

Run these scripts **in order**:

```powershell
.\.venv311\Scripts\python.exe Scraper.py
.\.venv311\Scripts\python.exe Preprocess.py
.\.venv311\Scripts\python.exe train_models.py
.\.venv311\Scripts\python.exe app.py
```

Once the server starts, open:

```text
http://127.0.0.1:5000
```

Press `CTRL + C` in the terminal to stop the server.

---

## 🔌 REST API Endpoints

### Health Check
```http
GET /health
```
Response: `{"status": "ok"}`

### Predict Outbreak (JSON)
```http
POST /api/predict
Content-Type: application/json
```

Sample body:
```json
{
  "news_text": "Heavy rainfall causes waterlogging and malaria outbreak",
  "temperature": 30,
  "humidity": 85,
  "rainfall": 250,
  "wind_speed": 8,
  "model": "nn"
}
```

`model` can be `nn` (Neural Network), `rf` (Random Forest), or `dt` (Decision Tree).

---

## ⚠️ Notes

- This Flask app runs in development mode. For production, use a WSGI server (e.g., Gunicorn/Waitress).
- Predictions depend on the generated dataset quality; retrain after updating data.
- Keep `models/` and `dataset/` out of version control unless you intentionally want to share large binaries.

---

## 👨‍🎓 Author

**Md. Aman Shams**  
B.Tech Major Project — JNTU Hyderabad  
GitHub: [@mdamanshams](https://github.com/mdamanshams)