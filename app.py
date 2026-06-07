from flask import Flask, request, render_template_string, jsonify
import pickle
import os
import traceback

APP = Flask(__name__)

# Attempt to load model at startup
MODEL_PATH = os.path.join(os.path.dirname(__file__), "random_forest.pkl")
model = None
model_error = None
try:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
except Exception as e:
    model_error = str(e)

HTML_FORM = """
<!doctype html>
<title>Rainfall Prediction</title>
<h2>Rainfall prediction (Random Forest)</h2>
{% if model_error %}
<p style="color:red">Model load error: {{model_error}}</p>
{% endif %}
<form method=post action="/predict">
  <label>Enter feature values as comma-separated numbers (e.g. 5.1,3.5,1.4,0.2):</label><br>
  <input name=features size=60 required><br><br>
  <input type=submit value=Predict>
</form>
"""


@APP.route('/', methods=['GET'])
def index():
    return render_template_string(HTML_FORM, model_error=model_error)


def parse_features(s):
    parts = [p.strip() for p in s.split(',') if p.strip()!='']
    return [float(p) for p in parts]


@APP.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded', 'details': model_error}), 500
    try:
        features_raw = request.form.get('features') or request.json.get('features')
        if features_raw is None:
            return jsonify({'error': 'No features provided'}), 400
        # Accept either list or comma-separated string
        if isinstance(features_raw, list):
            features = [float(x) for x in features_raw]
        else:
            features = parse_features(features_raw)

        # reshape for single sample
        X = [features]
        pred = model.predict(X)

        # If probability is available, return that too
        result = {'prediction': pred[0].item() if hasattr(pred[0], 'item') else pred[0]}
        if hasattr(model, 'predict_proba'):
            probs = model.predict_proba(X)[0].tolist()
            result['probabilities'] = probs

        return jsonify(result)
    except Exception as e:
        tb = traceback.format_exc()
        return jsonify({'error': str(e), 'trace': tb}), 500


if __name__ == '__main__':
    APP.run(host='0.0.0.0', port=5000, debug=True)
