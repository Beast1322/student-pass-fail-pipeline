"""Web UI: attendance / study hours / previous marks -> Pass/Fail + probability.
Pure-python prediction from model.json (exported pipeline numbers), Flask only.
Local: python app.py  -> http://127.0.0.1:5000
"""
import json, math, os
from flask import Flask, request, jsonify

app = Flask(__name__)
BASE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE, "model.json")) as f:
    M = json.load(f)

def predict(attendance, study_hours, previous_marks):
    x = [attendance, study_hours, previous_marks]
    # impute blanks with training means, then scale, then logistic formula
    x = [M["imputer_means"][i] if v is None else v for i, v in enumerate(x)]
    z = M["intercept"] + sum(
        M["coef"][i] * (x[i] - M["scaler_mean"][i]) / M["scaler_scale"][i]
        for i in range(3))
    p = 1 / (1 + math.exp(-z))          # sigmoid -> probability of Pass
    return ("Pass" if p >= 0.5 else "Fail"), round(p * 100, 1)

PAGE = """<!doctype html><html><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Student Pass/Fail Predictor</title>
<style>body{font-family:system-ui;background:#f8fafc;color:#1e293b;display:grid;place-items:center;min-height:100vh;margin:0}
.card{background:#fff;padding:28px;border-radius:16px;box-shadow:0 8px 30px #0001;width:min(420px,92vw)}
h1{font-size:22px;margin:0 0 4px}p{color:#64748b;margin:0 0 18px}
label{display:block;margin:12px 0 4px;font-weight:600}input{width:100%;padding:10px;border:1px solid #cbd5e1;border-radius:8px;box-sizing:border-box}
button{width:100%;margin-top:18px;padding:12px;border:0;border-radius:8px;background:#0f172a;color:#fff;font-weight:700;cursor:pointer}
#out{margin-top:18px;font-size:20px;font-weight:800;text-align:center}.bar{height:12px;background:#e2e8f0;border-radius:99px;overflow:hidden;margin-top:8px}
#fill{height:100%;background:#22c55e;width:0;transition:width .4s}small{color:#64748b}</style></head><body>
<div class=card><h1>Student Pass/Fail Predictor</h1>
<p>AI-239 Project 2 · Team Z · Logistic Regression pipeline</p>
<label>Attendance (%)</label><input id=a type=number min=0 max=100 value=75>
<label>Study hours per day</label><input id=s type=number min=0 max=16 step=0.1 value=3>
<label>Previous marks (%)</label><input id=m type=number min=0 max=100 value=60>
<button onclick=go()>Predict</button><div id=out></div>
<div class=bar><div id=fill></div></div><small id=meta></small></div>
<script>async function go(){const r=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({attendance:+a.value,study_hours:+s.value,previous_marks:+m.value})});const d=await r.json();
out.textContent=d.prediction+' — '+d.pass_probability+'% chance of passing';
out.style.color=d.prediction=='Pass'?'#16a34a':'#dc2626';fill.style.width=d.pass_probability+'%';
fill.style.background=d.prediction=='Pass'?'#22c55e':'#ef4444';
meta.textContent='Test accuracy '+d.metrics.test_accuracy+' · F1 '+d.metrics.f1}</script></body></html>"""

@app.route("/")
def home():
    return PAGE

@app.route("/predict", methods=["POST"])
def predict_route():
    d = request.get_json(force=True)
    try:
        label, prob = predict(float(d["attendance"]), float(d["study_hours"]),
                              float(d["previous_marks"]))
    except (KeyError, TypeError, ValueError):
        return jsonify(error="Send attendance, study_hours, previous_marks as numbers"), 400
    return jsonify(prediction=label, pass_probability=prob, metrics=M["metrics"])

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))

class _StripPrefix:
    def __init__(self, wsgi):
        self.wsgi = wsgi
    def __call__(self, environ, start_response):
        path = environ.get('PATH_INFO', '')
        if path.startswith('/api/index.py'):
            environ['PATH_INFO'] = path[len('/api/index.py'):] or '/'
        return self.wsgi(environ, start_response)

app.wsgi_app = _StripPrefix(app.wsgi_app)
