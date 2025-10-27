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

# import streamlit as st
# import pandas as pd
# import numpy as np
# import joblib
# from sklearn.preprocessing import LabelEncoder, StandardScaler
# from xgboost import XGBRegressor

# # Load the saved model components
# model = joblib.load('model_2.pkl')
# scaler = joblib.load('scaler.pkl')
# # We need to load the label encoders as well.
# # For this example, I'll create dummy encoders.
# # In your actual application, you should load the ones you saved.

# # --- Dummy Encoders (Replace with your loaded .pkl files) ---
# # This is a simplified list. You should use the classes_ attribute from your saved encoders.
# gender_classes = ['Female', 'Male']
# education_classes = ["Bachelor's", "Master's", 'PhD']
# job_title_classes = ['Account Manager', 'Accountant', 'Administrative Assistant',
#  'Business Analyst', 'Business Development Manager',
#  'Business Intelligence Analyst', 'CEO', 'Chief Data Officer',
#  'Chief Technology Officer', 'Content Marketing Manager', 'Copywriter',
#  'Creative Director', 'Customer Service Manager', 'Customer Service Rep',
#  'Customer Service Representative', 'Customer Success Manager',
#  'Customer Success Rep', 'Data Analyst', 'Data Entry Clerk', 'Data Scientist',
#  'Digital Content Producer', 'Digital Marketing Manager', 'Director',
#  'Director of Business Development', 'Director of Engineering',
#  'Director of Finance', 'Director of HR', 'Director of Human Capital',
#  'Director of Human Resources', 'Director of Marketing',
#  'Director of Operations', 'Director of Product Management',
#  'Director of Sales', 'Director of Sales and Marketing', 'Event Coordinator',
#  'Financial Advisor', 'Financial Analyst', 'Financial Manager',
#  'Graphic Designer', 'HR Generalist', 'HR Manager', 'Help Desk Analyst',
#  'Human Resources Director', 'IT Manager', 'IT Support',
#  'IT Support Specialist', 'Junior Account Manager', 'Junior Accountant',
#  'Junior Advertising Coordinator', 'Junior Business Analyst',
#  'Junior Business Development Associate',
#  'Junior Business Operations Analyst', 'Junior Copywriter',
#  'Junior Customer Support Specialist', 'Junior Data Analyst',
#  'Junior Data Scientist', 'Junior Designer', 'Junior Developer',
#  'Junior Financial Advisor', 'Junior Financial Analyst',
#  'Junior HR Coordinator', 'Junior HR Generalist', 'Junior Marketing Analyst',
#  'Junior Marketing Coordinator', 'Junior Marketing Manager',
#  'Junior Marketing Specialist', 'Junior Operations Analyst',
#  'Junior Operations Coordinator', 'Junior Operations Manager',
#  'Junior Product Manager', 'Junior Project Manager', 'Junior Recruiter',
#  'Junior Research Scientist', 'Junior Sales Representative',
#  'Junior Social Media Manager', 'Junior Social Media Specialist',
#  'Junior Software Developer', 'Junior Software Engineer',
#  'Junior UX Designer', 'Junior Web Designer', 'Junior Web Developer',
#  'Marketing Analyst', 'Marketing Coordinator', 'Marketing Manager',
#  'Marketing Specialist', 'Network Engineer', 'Office Manager',
#  'Operations Analyst', 'Operations Director', 'Operations Manager',
#  'Principal Engineer', 'Principal Scientist', 'Product Designer',
#  'Product Manager', 'Product Marketing Manager', 'Project Engineer',
#  'Project Manager', 'Public Relations Manager', 'Recruiter',
#  'Research Director', 'Research Scientist', 'Sales Associate',
#  'Sales Director', 'Sales Executive', 'Sales Manager',
#  'Sales Operations Manager', 'Sales Representative',
#  'Senior Account Executive', 'Senior Account Manager', 'Senior Accountant',
#  'Senior Business Analyst', 'Senior Business Development Manager',
#  'Senior Consultant', 'Senior Data Analyst', 'Senior Data Engineer',
#  'Senior Data Scientist', 'Senior Engineer', 'Senior Financial Advisor',
#  'Senior Financial Analyst', 'Senior Financial Manager',
#  'Senior Graphic Designer', 'Senior HR Generalist', 'Senior HR Manager',
#  'Senior HR Specialist', 'Senior Human Resources Coordinator',
#  'Senior Human Resources Manager', 'Senior Human Resources Specialist',
#  'Senior IT Consultant', 'Senior IT Project Manager',
#  'Senior IT Support Specialist', 'Senior Manager',
#  'Senior Marketing Analyst', 'Senior Marketing Coordinator',
#  'Senior Marketing Director', 'Senior Marketing Manager',
#  'Senior Marketing Specialist', 'Senior Operations Analyst',
#  'Senior Operations Coordinator', 'Senior Operations Manager',
#  'Senior Product Designer', 'Senior Product Development Manager',
#  'Senior Product Manager', 'Senior Product Marketing Manager',
#  'Senior Project Coordinator', 'Senior Project Manager',
#  'Senior Quality Assurance Analyst', 'Senior Research Scientist',
#  'Senior Researcher', 'Senior Sales Manager', 'Senior Sales Representative',
#  'Senior Scientist', 'Senior Software Architect',
#  'Senior Software Developer', 'Senior Software Engineer',
#  'Senior Training Specialist', 'Senior UX Designer', 'Social Media Manager',
#  'Social Media Specialist', 'Software Developer', 'Software Engineer',
#  'Software Manager', 'Software Project Manager', 'Strategy Consultant',
#  'Supply Chain Analyst', 'Supply Chain Manager', 'Technical Recruiter',
#  'Technical Support Specialist', 'Technical Writer', 'Training Specialist',
#  'UX Designer', 'UX Researcher', 'VP of Finance', 'VP of Operations',
#  'Web Developer']


# le_gender = LabelEncoder()
# le_gender.classes_ = np.array(gender_classes)

# le_education = LabelEncoder()
# le_education.classes_ = np.array(education_classes)

# le_job_title = LabelEncoder()
# le_job_title.classes_ = np.array(job_title_classes)


# # Streamlit App
# st.title("Employee Salary Prediction 💵")

# st.write("Enter the employee's details to predict their salary.")

# # Create input fields for user
# age = st.number_input("Age", min_value=18, max_value=70, value=30)
# gender = st.selectbox("Gender", options=gender_classes)
# education_level = st.selectbox("Education Level", options=education_classes)
# job_title = st.selectbox("Job Title", options=job_title_classes)
# years_of_experience = st.number_input("Years of Experience", min_value=0.0, max_value=40.0, value=5.0, step=0.5)

# # Prediction button
# if st.button("Predict Salary"):
#     # Preprocess the inputs
#     gender_encoded = le_gender.transform([gender])[0]
#     education_encoded = le_education.transform([education_level])[0]
#     job_title_encoded = le_job_title.transform([job_title])[0]

#     # Create a dataframe from the inputs
#     features = pd.DataFrame({
#         'Age': [age],
#         'Gender': [gender_encoded],
#         'Education Level': [education_encoded],
#         'Job Title': [job_title_encoded],
#         'Years of Experience': [years_of_experience]
#     })

#     # Scale the features
#     scaled_features = scaler.transform(features)

#     # Make a prediction
#     prediction = model.predict(scaled_features)
#     predicted_salary = round(prediction[0], 2)

#     st.success(f"Predicted Salary: ${predicted_salary:,.2f}")
# app.py

import pickle
import numpy as np
import pandas as pd  # <-- Make sure to import pandas
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

# Load the model and the dataframe
pipe = pickle.load(open('pipe.pkl', 'rb'))
df = pickle.load(open('df.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html',
                           company=sorted(df['Company'].unique()),
                           type=sorted(df['TypeName'].unique()),
                           ram=sorted(df['Ram'].unique()),
                           weight=sorted(df['Weight'].unique()),
                           touchscreen=sorted(df['Touchscreen'].unique()),
                           ips=sorted(df['Ips'].unique()),
                           ppi=sorted(df['ppi'].unique()),
                           cpu=sorted(df['Cpu_brand'].unique()),
                           hdd=sorted(df['HDD'].unique()),
                           ssd=sorted(df['SSD'].unique()),
                           gpu=sorted(df['Gpu_brand'].unique()),
                           os=sorted(df['os'].unique())
                           )

@app.route('/predict', methods=['POST'])
def predict():
    # Get data from the form
    company = request.form.get('Company')
    type = request.form.get('TypeName')
    ram = int(request.form.get('Ram'))
    weight = float(request.form.get('Weight'))
    touchscreen = int(request.form.get('Touchscreen'))
    ips = int(request.form.get('Ips'))
    ppi = float(request.form.get('ppi'))
    cpu = request.form.get('Cpu_brand')
    hdd = int(request.form.get('HDD'))
    ssd = int(request.form.get('SSD'))
    gpu = request.form.get('Gpu_brand')
    os = request.form.get('os')

    # ---- START OF THE FIX ----

    # Create a dictionary with the received data
    data = {
        'Company': [company],
        'TypeName': [type],
        'Ram': [ram],
        'Weight': [weight],
        'Touchscreen': [touchscreen],
        'Ips': [ips],
        'ppi': [ppi],
        'Cpu_brand': [cpu],
        'HDD': [hdd],
        'SSD': [ssd],
        'Gpu_brand': [gpu],
        'os': [os]
    }
    
    # Create a one-row pandas DataFrame from the dictionary
    input_df = pd.DataFrame(data)

    # Make the prediction using the DataFrame
    # The result is the log-transformed price, so we use np.exp() to get the actual price
    prediction = np.exp(pipe.predict(input_df)[0])

    # ---- END OF THE FIX ----

    # Return the result rounded to two decimal places
    return render_template('index.html', prediction_text='Predicted Price is ₹{}'.format(round(prediction, 2)))

if __name__ == '__main__':
    app.run(debug=True)
