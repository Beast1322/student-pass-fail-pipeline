# Simple Vercel app for Project 2. Training code is in main.py:
# 200 students, score = attendance*0.4 + marks*0.5 + study_hours*2 (+ noise),
# Pass if score > 55. This app uses that same simple rule, Flask only.
import math
from flask import Flask, request, jsonify

app = Flask(__name__)

PAGE = '''<!doctype html><html><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Student Pass/Fail Predictor</title>
<style>body{font-family:system-ui;background:#f8fafc;display:grid;place-items:center;min-height:100vh;margin:0}
.card{background:#fff;padding:28px;border-radius:16px;box-shadow:0 8px 30px #0001;width:min(420px,92vw)}
label{display:block;margin:12px 0 4px;font-weight:600}input{width:100%;padding:10px;box-sizing:border-box}
button{width:100%;margin-top:18px;padding:12px;border:0;border-radius:8px;background:#0f172a;color:#fff;cursor:pointer}
#out{margin-top:18px;font-size:20px;font-weight:800;text-align:center}</style></head><body>
<div class=card><h1>Student Pass/Fail Predictor</h1>
<p>Project 2 - trained on 200 students (see main.py)</p>
<label>Attendance (%)</label><input id=a type=number min=0 max=100 value=75>
<label>Previous marks (%)</label><input id=m type=number min=0 max=100 value=60>
<label>Study hours per day</label><input id=s type=number min=0 max=10 step=0.1 value=3>
<button onclick=go()>Predict</button><div id=out></div></div>
<script>async function go(){let r=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({attendance:+a.value,marks:+m.value,study_hours:+s.value})});
let d=await r.json();out.textContent=d.result+' - '+d.probability+'% pass probability (score '+d.score+')'}</script>
</body></html>'''

# Vercel rewrites every path to /app.py, so handle GET (page) and POST (predict) there too.
@app.route('/', methods=['GET', 'POST'])
@app.route('/app.py', methods=['GET', 'POST'])
def home():
    return predict() if request.method == 'POST' else PAGE

@app.route('/api/predict', methods=['POST'])
def predict():
    d = request.get_json(force=True)
    attendance = float(d.get('attendance', 0))
    marks = float(d.get('marks', d.get('previous_marks', 0)))
    study = float(d.get('study_hours', 0))
    score = attendance * 0.4 + marks * 0.5 + study * 2
    prob = 1 / (1 + math.exp(-(score - 55) / 5))
    return jsonify(result='Pass' if score > 55 else 'Fail',
                   score=round(score, 1), probability=round(prob * 100, 1))

if __name__ == '__main__':
    app.run(debug=True)
