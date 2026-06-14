import os
import PyPDF2
from werkzeug.utils import secure_filename
import pandas as pd
import random
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# --- 1. Load and Train Model on Startup ---
print("Loading data and training SVM model...")
dataset = pd.read_csv('./Placement_Data_Full_Class.csv')

# Drop unused and MBA columns
dataset.drop(['salary','sl_no', 'mba_p', 'specialisation'], axis=1, inplace=True)

# Outliers removal (as in notebook)
dataset = dataset[~(dataset['degree_p']>=90)]
dataset = dataset[~(dataset['hsc_p']>=95)]

# Save expected dummy columns
features_to_split = ['hsc_s','degree_t']
for feature in features_to_split:
    dummy = pd.get_dummies(dataset[feature])
    dataset = pd.concat([dataset, dummy], axis=1)
    dataset.drop(feature, axis=1, inplace=True)

dataset.rename(columns={"Others": "Other_Degree"}, inplace=True)

# Save encoders
encoders = {}
columns_to_encode = ['gender','ssc_b', 'hsc_b','workex']
for column in columns_to_encode:
    enc = LabelEncoder()
    dataset[column] = enc.fit_transform(dataset[column])
    encoders[column] = enc

# Target variable encoding
status_enc = LabelEncoder()
dataset['status'] = status_enc.fit_transform(dataset['status'])

x = dataset.loc[:, dataset.columns != 'status']
y = dataset.loc[:, 'status']

# Save training columns for inference
training_columns = x.columns.tolist()

sc = StandardScaler()
x_scaled = sc.fit_transform(x)

# Train SVM
clf = SVC(kernel="linear", probability=True)
clf.fit(x_scaled, y)
print("Model trained successfully!")

# --- 2. Define Flask Routes ---

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.form.to_dict()
        
        # Check for resume file
        if 'resume' not in request.files or request.files['resume'].filename == '':
            return jsonify({'status': 'error', 'message': 'Please upload your resume (PDF).'})
        
        file = request.files['resume']
        if not file.filename.lower().endswith('.pdf'):
            return jsonify({'status': 'error', 'message': 'Only PDF files are allowed for the resume.'})
            
        # Create a single row dataframe with zeros for all training columns
        input_df = pd.DataFrame(0, index=[0], columns=training_columns)
        
        # 1. Fill Numerical Features
        input_df['ssc_p'] = float(data['ssc_p'])
        input_df['hsc_p'] = float(data['hsc_p'])
        input_df['degree_p'] = float(data['degree_p'])
        input_df['etest_p'] = float(data['etest_p'])
        
        # 2. Fill Label Encoded Features
        for col in columns_to_encode:
            # Handle unseen labels just in case, though dropdowns prevent this
            val = data[col]
            if val in encoders[col].classes_:
                input_df[col] = encoders[col].transform([val])[0]
            else:
                input_df[col] = 0 # Default fallback
                
        # 3. Fill Dummy Features (hsc_s, degree_t)
        hsc_s_val = data['hsc_s']
        if hsc_s_val in input_df.columns:
            input_df[hsc_s_val] = 1
            
        degree_t_val = data['degree_t']
        if degree_t_val == 'Others':
            degree_t_val = 'Other_Degree' # As renamed in training
        if degree_t_val in input_df.columns:
            input_df[degree_t_val] = 1

        # Scale the input
        input_scaled = sc.transform(input_df)
        
        # Predict
        prediction = clf.predict(input_scaled)[0]
        
        # Get the probability specifically for the 'Placed' class
        placed_idx = list(status_enc.classes_).index('Placed')
        hired_prob = clf.predict_proba(input_scaled)[0][placed_idx]
        
        result_label = status_enc.inverse_transform([prediction])[0] # 'Placed' or 'Not Placed'
        hired_percent = round(hired_prob * 100, 2)
        
        # --- Handle Resume Upload & Claude API ---
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        resume_text = ""
        try:
            with open(filepath, 'rb') as f:
                reader = PyPDF2.PdfReader(f)
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        resume_text += page_text
        except Exception as e:
            return jsonify({'status': 'error', 'message': 'Failed to read PDF resume: ' + str(e)})
        finally:
            if os.path.exists(filepath):
                os.remove(filepath)
                
        # --- Mock AI Resume Evaluation System ---
        keywords = ['python', 'java', 'c++', 'javascript', 'react', 'sql', 'machine learning', 'data analysis', 'html', 'css', 'leadership', 'communication', 'teamwork', 'project', 'algorithm']
        found_skills = [word.capitalize() for word in keywords if word in resume_text.lower()]
        
        word_count = len(resume_text.split())
        
        # Generate dynamic mock feedback based on text
        feedback_points = []
        
        # Check Keyword Density
        if len(found_skills) >= 3:
            feedback_points.append(f"✅ Strong technical profile detected. We identified key skills including: {', '.join(found_skills[:4])}.")
        else:
            feedback_points.append("⚠️ Your resume lacks specific industry keywords. Make sure to clearly list your programming languages, tools, and soft skills.")
            
        # Check Length
        if word_count < 100:
            feedback_points.append("⚠️ Your resume seems a bit too short. Elaborate more on your projects and experiences using the STAR method (Situation, Task, Action, Result).")
        elif word_count > 800:
            feedback_points.append("⚠️ Your resume is quite long and might be hard for recruiters to scan quickly. Try to condense it to one page.")
        else:
            feedback_points.append("✅ Excellent resume length. It is concise, readable, and well-structured.")
            
        # Add a random actionable tip
        random_tips = [
            "Consider adding quantifiable metrics to your project descriptions (e.g., 'Improved efficiency by 20%').",
            "Make sure your GitHub or Portfolio links are clearly visible at the top of your resume.",
            "Tailor your 'Objective' or 'Summary' section to match the specific role you are applying for."
        ]
        feedback_points.append(f"💡 Pro-Tip: {random.choice(random_tips)}")
        
        # Combine into final string
        mock_ai_feedback = "Here is your Automated Resume Analysis:\n\n" + "\n\n".join(feedback_points)
        
        return jsonify({
            'status': 'success',
            'prediction': result_label,
            'probability': hired_percent,
            'feedback': mock_ai_feedback
        })
        
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
