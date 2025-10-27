import pickle
import numpy as np
import pandas as pd
from flask import Flask, request, render_template

app = Flask(__name__)

# Load the model pipeline and options data
pipe = pickle.load(open('pipe.pkl', 'rb'))
df = pickle.load(open('df.pkl', 'rb'))  # df should contain columns with categorical values for dropdowns

@app.route('/')
def home():
    return render_template(
        'index.html',
        job_titles=sorted(df['Job Title'].unique()),
        education_levels=sorted(df['Education Level'].unique()),
        genders=sorted(df['Gender'].unique())
    )

@app.route('/predict', methods=['POST'])
def predict():
    # Collect user input
    age = int(request.form.get('Age'))
    gender = request.form.get('Gender')
    education_level = request.form.get('Education Level')
    job_title = request.form.get('Job Title')
    years_of_experience = float(request.form.get('Years of Experience'))

    # Prepare the input as a pandas DataFrame
    input_df = pd.DataFrame({
        'Age': [age],
        'Gender': [gender],
        'Education Level': [education_level],
        'Job Title': [job_title],
        'Years of Experience': [years_of_experience]
    })

    # Make the prediction
    predicted_salary = pipe.predict(input_df)[0]

    return render_template(
        'index.html',
        prediction_text=f"Predicted Salary: ₹{round(predicted_salary, 2):,.2f}",
        job_titles=sorted(df['Job Title'].unique()),
        education_levels=sorted(df['Education Level'].unique()),
        genders=sorted(df['Gender'].unique())
    )

if __name__ == '__main__':
    app.run(debug=True)
