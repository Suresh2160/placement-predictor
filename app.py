import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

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
        data = request.json
        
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
        
        return jsonify({
            'status': 'success',
            'prediction': result_label,
            'probability': round(hired_prob * 100, 2)
        })
        
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
