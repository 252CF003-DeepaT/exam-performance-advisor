#!/usr/bin/env python
# coding: utf-8

# In[4]:


# ======= Complete Flask API + HTML Form + Weak Subjects (Jupyter Notebook) =======
from flask import Flask, request, jsonify, render_template_string
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.ensemble import RandomForestRegressor
import threading

# ===================== DATA & MODEL =====================
csv_path = 'weak_subjects_dataset_500.csv'  # ✅ Correct dataset filename
df = pd.read_csv(csv_path)

# Pivot the data to make one row per Student_ID with columns per subject
df_pivot = df.pivot(index='Student_ID', columns='Subject', values=['Past_Marks', 'Study_Hours', 'Difficulty', 'Score'])
df_pivot.columns = [f'{col[0]}_{col[1]}' for col in df_pivot.columns]
df_pivot.reset_index(inplace=True)

subjects = ['Computer', 'English', 'History', 'Math', 'Science']

# Feature list
feat_list = []
for s in subjects:
    feat_list += [f'Past_Marks_{s}', f'Study_Hours_{s}', f'Difficulty_{s}']

X = df_pivot[feat_list].values
y = df_pivot[[f'Score_{s}' for s in subjects]].values

# Train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = MultiOutputRegressor(RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
model.fit(X_train, y_train)

# Save model
joblib.dump(model, 'model.pkl')
print('✅ Model trained and saved as model.pkl')

# ===================== FLASK API =====================
app = Flask(__name__)
model = joblib.load('model.pkl')

# API route: predict scores + weak subjects
@app.route('/weak_subjects', methods=['POST'])
def weak_subjects():
    data = request.get_json()
    missing_features = [f for f in feat_list if f not in data]
    if missing_features:
        return jsonify({'error': f'Missing features: {missing_features}'}), 400

    try:
        X_input = np.array([float(data[f]) for f in feat_list]).reshape(1, -1)
    except ValueError as e:
        return jsonify({'error': f'Invalid feature value: {str(e)}'}), 400

    y_pred_input = model.predict(X_input)[0]
    output = {s: float(score) for s, score in zip(subjects, y_pred_input)}

    # Determine weak subjects
    threshold = 60
    weak = [s for s, score in output.items() if score < threshold]

    result = {
        "predicted_scores": output,
        "weak_subjects": weak
    }
    return jsonify(result)

# Homepage route
@app.route('/')
def home():
    return "<h3>Student Score Predictor API is running. Use /form in browser or POST /weak_subjects.</h3>"

# ===================== HTML FORM =====================
form_html = '''
<!DOCTYPE html>
<html>
<head>
    <title>Student Score Predictor</title>
</head>
<body>
    <h2>Student Score Predictor</h2>
    <form method="POST" action="/submit">
        {% for s in subjects %}
            <h4>{{ s }}</h4>
            Past Marks: <input type="number" name="Past_Marks_{{ s }}" step="any" required><br>
            Study Hours: <input type="number" name="Study_Hours_{{ s }}" step="any" required><br>
            Difficulty: <input type="number" name="Difficulty_{{ s }}" step="any" required><br><br>
        {% endfor %}
        <input type="submit" value="Predict Scores">
    </form>
</body>
</html>
'''

@app.route('/form')
def show_form():
    return render_template_string(form_html, subjects=subjects)

@app.route('/submit', methods=['POST'])
def handle_form():
    try:
        # Collect form data
        data = {key: float(value) for key, value in request.form.items()}

        # Predict
        X_input = np.array([data[f] for f in feat_list]).reshape(1, -1)
        y_pred_input = model.predict(X_input)[0]
        output = {s: float(score) for s, score in zip(subjects, y_pred_input)}

        # Weak subjects
        threshold = 60
        weak_subjects_list = [s for s, score in output.items() if score < threshold]

        # Build HTML output
        result_html = "<h3>Predicted Scores:</h3>"
        for s, score in output.items():
            if s in weak_subjects_list:
                result_html += f"<span style='color:red'>{s}: {score:.2f}</span><br>"
            else:
                result_html += f"{s}: {score:.2f}<br>"

        if weak_subjects_list:
            result_html += "<h3>Weak Subjects:</h3>"
            result_html += ", ".join(weak_subjects_list)
        else:
            result_html += "<h3>No weak subjects!</h3>"

        result_html += '<br><br><a href="/form">Predict Again</a>'
        return result_html

    except Exception as e:
        return f"Error: {str(e)}"

# ===================== RUN FLASK IN JUPYTER =====================
def run_flask():
    app.run(debug=False, use_reloader=False)

# Start Flask in a separate thread
thread = threading.Thread(target=run_flask)
thread.start()


# In[5]:


import requests

url = "http://127.0.0.1:5000/weak_subjects"
data = {
    "Past_Marks_Computer": 80,
    "Study_Hours_Computer": 3,
    "Difficulty_Computer": 2,
    "Past_Marks_English": 55,
    "Study_Hours_English": 2,
    "Difficulty_English": 3,
    "Past_Marks_History": 70,
    "Study_Hours_History": 2,
    "Difficulty_History": 3,
    "Past_Marks_Math": 45,
    "Study_Hours_Math": 1,
    "Difficulty_Math": 4,
    "Past_Marks_Science": 78,
    "Study_Hours_Science": 3,
    "Difficulty_Science": 2
}

response = requests.post(url, json=data)
print(response.json())


# In[ ]:




