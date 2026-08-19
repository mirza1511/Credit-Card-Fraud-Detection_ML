 🛡️ SentinelPay AI — Real-Time Credit Card Fraud Detection Platform

An end-to-end machine learning platform that detects fraudulent credit card
transactions in real time. Built with a trained ML model at its core and a
modern, animated dashboard on top — designed to feel like a real fintech
fraud-monitoring product, not a classroom script.

---

 💡 Why This Project Exists

Credit card fraud is one of the fastest-growing threats in digital finance.
Every year, billions of dollars are lost to stolen card details, cloned
cards, and account takeovers — and most victims only discover it **after**
the money is already gone. Traditional static, rule-based checks
("block if amount > $X") are too rigid and too slow to keep up with how
quickly fraud tactics evolve.

SentinelPay AI was built to tackle this problem the way real banks and
payment processors do: by learning the *behavioral fingerprint* of a
transaction — where it happened, how much, how fast after the last one,
how far from home — and scoring its fraud risk instantly, before the
transaction is approved.

---

 ✨ What Makes This Stand Out

- 🎯 Real ML pipeline — a Random Forest classifier trained on
  realistic, fraud-pattern-embedded transaction data (not a toy example).
- 🖥️ Premium, animated GUI — dark-themed dashboard with a gradient
  animated hero, glowing live-status indicator, hover effects, and
  smooth transitions.
- 🌍 Live Fraud Map — a world map showing exactly where fraudulent
  transactions are originating from, sized by fraud volume.
- 📡 Live Feed Simulator — watch transactions stream in one-by-one
  in real time, with instant toast pop-up alerts the moment fraud is
  caught, just like a live bank monitoring wall.
- ⚡ Live Detection — score any transaction instantly with a visual
  risk gauge and a plain-English action recommendation.
- 📂 Batch Analysis — upload a CSV and scan thousands of transactions
  in one click, then download the flagged results.
- 📊 Model Insights — ROC curve, confusion matrix, feature importance,
  and full classification report for a transparent view of model quality.
- 📈 Overview Dashboard — KPI cards, fraud-by-hour trends, category
  breakdown, and amount distribution that tell the full story of the data.

---

🗂️ Project Structure

```
fraud_project/
├── app.py                  # Main Streamlit dashboard (run this)
├── train_model.py          # Trains & saves the ML model
├── generate_data.py        # Generates the synthetic dataset
├── requirements.txt        # Python dependencies
├── data/
│   └── creditcard_transactions.csv
├── model/
│   ├── fraud_model.pkl
│   ├── scaler.pkl
│   ├── merchant_encoder.pkl
│   └── metrics.json
```

---

 🚀 How to Run

 1. Install dependencies
```bash
pip install -r requirements.txt
```
If `pip` or `streamlit` isn't recognized as a command, use:
```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

 2. (Optional) Regenerate data & retrain the model
The trained model is already included, but you can rebuild it from scratch:
```bash
python generate_data.py
python train_model.py
```

 3. Launch the dashboard
```bash
streamlit run app.py
```
Then open the local URL shown in the terminal — usually `http://localhost:8501`.

---

 🧠 How the Model Works

The model looks at 10 behavioral features per transaction:

| Feature | Why it matters |
|---|---|
| Amount | Fraudsters often make unusually large purchases |
| Hour of day | Fraud spikes at odd hours (late night / early morning) |
| Distance from home | Transactions far from the cardholder's home are riskier |
| Distance from last transaction | Impossible-travel patterns signal card cloning |
| Merchant category | Electronics/jewelry/online are common fraud targets |
| Transactions in last 24h | A sudden burst of activity is a red flag |
| Online vs in-person | Card-not-present transactions carry more risk |
| Card present | Physical card swipe vs. manual entry |
| Foreign transaction | Cross-border activity increases risk |
| Account age | Very new accounts are used more often in fraud rings |

A Random Forest Classifier (300 trees, balanced class weights) is trained
on this data and outputs a fraud probability (0–100%) for every transaction.

---

 📸 Suggested Demo Flow (for a presentation)

1. Overview — show the KPIs, trends, and the global fraud hotspot map to set up the problem.
2. Live Feed — hit "Start Live Simulation" and let transactions stream in with real-time fraud alerts popping up. This is the showstopper. 🔥
3. Live Detection — manually type in a large, late-night, far-from-home transaction and watch the risk gauge jump to "HIGH RISK" instantly.
4. Batch Analysis — run the demo scan on 100 transactions and download the flagged report.
5. Model Insights — show the ROC-AUC and confusion matrix to prove the model is genuinely accurate, not just good-looking.

---

 🛣️ Future Roadmap — What Could Be Added Next

This platform is built to grow. Natural next steps to make it even more
powerful and production-ready:

- 🤖 Deep learning upgrade — add an LSTM or autoencoder-based anomaly
  detector to catch novel fraud patterns the Random Forest hasn't seen before.
- 🧩 Explainable AI (SHAP/LIME) — show *exactly* why a specific
  transaction was flagged, feature by feature, for full transparency.
- 🕸️ Graph-based fraud ring detection — model relationships between
  cards, devices, and merchants to catch coordinated fraud rings, not just
  single suspicious transactions.
- 📲 Real-time alerts via SMS/Email/Push — integrate Twilio or Firebase
  so cardholders get notified the instant a risky transaction is caught.
- 🗄️ Database integration — move from CSV to PostgreSQL/MongoDB for
  real transaction storage, history, and audit trails.
- 🔐 User authentication & roles — a secure login system with separate
  views for bank analysts, admins, and auditors.
- ☁️ Cloud deployment & CI/CD — deploy on Streamlit Cloud, AWS, or
  Azure with automated testing and deployment pipelines.
- 🔄 Real-time streaming pipeline — replace the CSV batch flow with
  Kafka/Spark Streaming to process live transaction feeds at scale.
- 🌐 Multi-currency & multi-region support — adapt risk scoring to
  different currencies, banking regulations, and regional spending norms.
- 📱 Mobile companion app — a lightweight app for cardholders to
  approve/deny flagged transactions on the spot.
- 🧾 Automated PDF fraud reports — generate polished, downloadable
  incident reports for compliance and audit purposes.
- 🕵️ Device & behavioral fingerprinting — factor in device ID, typing
  patterns, and browser fingerprint for even sharper online-fraud detection.

---

 🔧 Tech Stack

| Layer | Technology |
|---|---|
| ML Model | Random Forest Classifier (scikit-learn) |
| Data Processing | Pandas, NumPy |
| Dashboard / GUI | Streamlit |
| Visualizations | Plotly |
| Deployment Ready | Streamlit Cloud / Docker |

---

 📜 Disclaimer
This project uses a **synthetically generated dataset** that mimics realistic
fraud patterns, since genuine banking data is private and regulated. All
transaction records, IDs, and amounts are artificial.

Author : Mirza Bilal
