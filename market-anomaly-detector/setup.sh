#!/bin/bash
echo "📈 Setting up Market Anomaly Detector..."

python -m venv venv
source venv/bin/activate

pip install -r requirements.txt

python src/data/fetch_data.py
python src/models/xgb_classifier.py
python src/models/anomaly_detector.py
python src/models/lstm_model.py

echo "✅ Setup complete!"
echo "Run: streamlit run app/streamlit_app.py"
