# AI-Based Cybersecurity Threat Intelligence System

## Project Overview
An AI-powered cybersecurity system developed to detect and classify malicious network traffic using Machine Learning techniques and the CICIDS2017 dataset.

## Technologies Used
- Python
- Flask
- Scikit-learn
- Pandas and NumPy
- Scapy
- HTML, CSS and JavaScript

## Key Features
- **Network Traffic Classification:** Identifies and classifies suspicious network traffic using a Random Forest model.
- **Anomaly Detection:** Uses Isolation Forest to identify unusual network traffic patterns.
- **Single Traffic Analysis:** Analyzes individual network traffic records.
- **Batch CSV Analysis:** Processes multiple network traffic records from CSV files.
- **System Log Analysis:** Analyzes system logs and identifies suspicious activities.
- **Live Network Monitoring:** Captures network packets using Scapy and extracts network flow features.
- **Interactive Dashboard:** Displays analysis results, threat statistics and downloadable reports.

## Machine Learning Models
- Random Forest Classifier
- Isolation Forest

## Project Structure
```text
AI-Cybersecurity-Threat-Intelligence/
├── models/
├── templates/
├── static/
├── utils/
├── app.py
├── live_monitor.py
├── system_log_analyzer.py
├── train_model.py
├── train_model_validated.py
├── train_anomaly.py
├── requirements.txt
└── README.md
```

## Setup and Execution

1. Clone the repository:
   `git clone https://github.com/pramita-06/AI-Cybersecurity-Threat-Intelligence.git`

2. Navigate to the project folder:
   `cd AI-Cybersecurity-Threat-Intelligence`

3. Create a virtual environment:
   `python -m venv venv`

4. Activate the virtual environment:
   `venv\Scripts\activate`

5. Install dependencies:
   `pip install -r requirements.txt`

6. Run the Flask application:
   `python app.py`

7. Open the local dashboard at:
   `http://127.0.0.1:5000`

## Dataset
The CICIDS2017 dataset is not included in this repository. Users must obtain the dataset separately if they wish to reproduce the training and preprocessing workflow

## Random Forest Classifier

The Random Forest algorithm is used to classify network traffic into different categories, including benign and malicious activities. It uses multiple decision trees to improve prediction accuracy and helps identify potential cybersecurity threats.

## Isolation Forest

Isolation Forest is an unsupervised machine learning algorithm used for anomaly detection. It identifies unusual network traffic patterns that may indicate suspicious or potentially malicious activities.
## Applications

- Network traffic monitoring and analysis.
- Detection of suspicious network activities.
- Identification of potential cyberattacks.
- Security log analysis.
- Supporting cybersecurity threat investigation.

## Team Members
- G BHARGAVI
- JYOTHI
- PRAMITA
- SINCHANA D P

## Project Purpose
Developed as an academic project to explore the application of Machine Learning in network threat detection, anomaly identification and cybersecurity monitoring.
