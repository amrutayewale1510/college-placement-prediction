import os
import pickle
import numpy as np
from flask import Flask, render_template_string, request

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knn.pkl")

with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>KNN Classifier · CGPA & IQ Predictor</title>
  <style>
    :root {
      --bg: #0f172a;
      --card: #1e293b;
      --card-border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --accent-hover: #0284c7;
      --success-bg: rgba(16, 185, 129, 0.14);
      --success-border: rgba(16, 185, 129, 0.45);
      --success-text: #6ee7b7;
      --error-bg: rgba(239, 68, 68, 0.14);
      --error-border: rgba(239, 68, 68, 0.45);
      --error-text: #fca5a5;
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }

    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      background: radial-gradient(circle at top, #172554 0%, var(--bg) 58%);
      color: var(--text);
      min-height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 24px;
    }

    .container {
      width: 100%;
      max-width: 480px;
      background: var(--card);
      border: 1px solid var(--card-border);
      border-radius: 18px;
      padding: 32px;
      box-shadow: 0 24px 48px rgba(0, 0, 0, 0.35);
    }

    .badge {
      display: inline-block;
      font-size: 12px;
      font-weight: 600;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      color: var(--accent);
      background: rgba(56, 189, 248, 0.12);
      border: 1px solid rgba(56, 189, 248, 0.3);
      padding: 5px 10px;
      border-radius: 999px;
      margin-bottom: 14px;
    }

    h1 {
      font-size: 1.65rem;
      font-weight: 700;
      line-height: 1.25;
      margin-bottom: 8px;
    }

    .subtitle {
      color: var(--muted);
      font-size: 0.95rem;
      line-height: 1.5;
      margin-bottom: 24px;
    }

    .form-group {
      margin-bottom: 18px;
    }

    label {
      display: flex;
      justify-content: space-between;
      font-size: 0.9rem;
      font-weight: 600;
      margin-bottom: 8px;
      color: #e2e8f0;
    }

    label span {
      color: var(--muted);
      font-weight: 400;
      font-size: 0.8rem;
    }

    input[type="number"] {
      width: 100%;
      padding: 12px 14px;
      border-radius: 10px;
      border: 1px solid var(--card-border);
      background: #0f172a;
      color: var(--text);
      font-size: 1rem;
      transition: border-color 0.2s, box-shadow 0.2s;
    }

    input[type="number"]:focus {
      outline: none;
      border-color: var(--accent);
      box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.2);
    }

    button {
      width: 100%;
      margin-top: 6px;
      padding: 13px 18px;
      border: none;
      border-radius: 10px;
      background: var(--accent);
      color: #082f49;
      font-size: 1rem;
      font-weight: 700;
      cursor: pointer;
      transition: background-color 0.2s, transform 0.1s;
    }

    button:hover {
      background: var(--accent-hover);
      color: #ffffff;
    }

    button:active {
      transform: scale(0.99);
    }

    .result-box {
      margin-top: 22px;
      padding: 16px 18px;
      border-radius: 12px;
      background: var(--success-bg);
      border: 1px solid var(--success-border);
      color: var(--success-text);
    }

    .result-title {
      font-size: 0.8rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      opacity: 0.9;
      margin-bottom: 4px;
    }

    .result-value {
      font-size: 1.35rem;
      font-weight: 700;
    }

    .result-meta {
      margin-top: 6px;
      font-size: 0.85rem;
      color: #cbd5e1;
    }

    .error-box {
      margin-top: 22px;
      padding: 14px 16px;
      border-radius: 12px;
      background: var(--error-bg);
      border: 1px solid var(--error-border);
      color: var(--error-text);
      font-size: 0.92rem;
    }
  </style>
</head>
<body>
  <div class="container">
    <div class="badge">K-Nearest Neighbors · scikit-learn</div>
    <h1>CGPA &amp; IQ Predictor</h1>
    <p class="subtitle">
      Enter CGPA and IQ values to run inference with your trained <code>knn.pkl</code> model.
    </p>

    <form method="POST" action="/">
      <div class="form-group">
        <label for="cgpa">
          CGPA
          <span>Feature 1</span>
        </label>
        <input
          type="number"
          step="any"
          id="cgpa"
          name="cgpa"
          placeholder="e.g., 8.4"
          value="{{ cgpa if cgpa is not none else '' }}"
          required
        />
      </div>

      <div class="form-group">
        <label for="iq">
          IQ
          <span>Feature 2</span>
        </label>
        <input
          type="number"
          step="any"
          id="iq"
          name="iq"
          placeholder="e.g., 115"
          value="{{ iq if iq is not none else '' }}"
          required
        />
      </div>

      <button type="submit">Predict Class</button>
    </form>

    {% if error %}
      <div class="error-box">{{ error }}</div>
    {% endif %}

    {% if prediction is not none %}
      <div class="result-box">
        <div class="result-title">Predicted Class</div>
        <div class="result-value">Class {{ prediction }}</div>
        {% if probabilities is not none %}
          <div class="result-meta">
            Class probabilities:
            {% for cls, prob in probabilities %}
              Class {{ cls }}: {{ "%.1f"|format(prob * 100) }}%{% if not loop.last %} · {% endif %}
            {% endfor %}
          </div>
        {% endif %}
      </div>
    {% endif %}
  </div>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    probabilities = None
    error = None
    cgpa_val = None
    iq_val = None

    if request.method == "POST":
        try:
            cgpa_raw = request.form.get("cgpa", "").strip()
            iq_raw = request.form.get("iq", "").strip()

            cgpa_val = float(cgpa_raw)
            iq_val = float(iq_raw)

            features = np.array([[cgpa_val, iq_val]], dtype=np.float64)
            pred = model.predict(features)[0]
            prediction = int(pred) if isinstance(pred, (np.integer, int)) else pred

            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(features)[0]
                classes = getattr(model, "classes_", range(len(probs)))
                probabilities = list(zip(classes, probs))
        except ValueError:
            error = "Please enter valid numeric values for both CGPA and IQ."
        except Exception as exc:
            error = f"Prediction failed: {exc}"

    return render_template_string(
        HTML_TEMPLATE,
        prediction=prediction,
        probabilities=probabilities,
        error=error,
        cgpa=cgpa_val,
        iq=iq_val,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
