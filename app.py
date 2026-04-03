from flask import Flask, render_template, request
import pandas as pd
import pickle

app = Flask(__name__)

# Load trained model
model = pickle.load(open("heart_model.pkl", "rb"))

# Training columns from your model
model_columns = [
    'id', 'age', 'trestbps', 'chol', 'thalch', 'oldpeak', 'ca',
    'sex_Male',
    'dataset_Hungary',
    'dataset_Switzerland',
    'dataset_VA Long Beach',
    'cp_atypical angina',
    'cp_non-anginal',
    'cp_typical angina',
    'fbs_True',
    'restecg_normal',
    'restecg_st-t abnormality',
    'exang_True',
    'slope_flat',
    'slope_upsloping',
    'thal_normal',
    'thal_reversable defect'
]

# Home route
@app.route("/")
def home():
    return render_template("index.html")

# Predict route
@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get form data
        input_data = request.form.to_dict()

        # Convert numeric columns to float
        numeric_cols = ['id', 'age', 'trestbps', 'chol', 'thalch', 'oldpeak', 'ca']
        for col in numeric_cols:
            input_data[col] = float(input_data[col])

        # Convert to DataFrame
        df = pd.DataFrame([input_data])

        # Apply same preprocessing as training
        df = pd.get_dummies(df, drop_first=True)

        # Match training columns
        df = df.reindex(columns=model_columns, fill_value=0)

        # Predict
        prediction = model.predict(df)

        if prediction[0] == 1:
            result = "Heart Disease Detected"
        else:
            result = "No Heart Disease"

        return render_template("index.html", prediction_text=result)

    except Exception as e:
        return f"Error occurred: {e}"


if __name__ == "__main__":
    app.run(debug=True)
