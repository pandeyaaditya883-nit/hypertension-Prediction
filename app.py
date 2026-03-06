"""
HyperSense - Hypertension Prediction System
Flask Web Application
"""

from flask import Flask, render_template, request, jsonify
from predict import HypertensionPredictor
import logging

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)
predictor = HypertensionPredictor()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        result = predictor.predict(data)
        return jsonify({'success': True, 'result': result})
    except Exception as e:
        logging.error(f"Prediction error: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/health')
def health():
    return jsonify({'status': 'ok', 'model': 'Random Forest v2.4'})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
