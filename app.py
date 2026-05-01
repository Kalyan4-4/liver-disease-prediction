from flask import Flask, render_template, request, redirect, url_for, session
import numpy as np
import pandas as pd
from joblib import load
from datetime import timedelta

app = Flask(__name__, template_folder='templates')
app.secret_key = 'your_secret_key'
app.permanent_session_lifetime = timedelta(days=1)

# Load trained model
model = load('Liver2.pkl')

# In-memory storage for user details (replace with a database in a production app)
users = {}

@app.route('/')
def index():
    if 'username' in session:
        return redirect(url_for('home'))
    else:
        return redirect(url_for('login'))

@app.route('/home', methods=['GET'])
def home():
    if 'username' in session:
        return render_template('home.html')
    else:
        return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        # Authenticate user
        if username in users and users[username]['password'] == password:
            session['username'] = username
            return redirect(url_for('home'))
        else:
            return 'Invalid credentials, please try again.'
    return render_template('login.html')


@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        email = request.form['email']
        first_name = request.form['first_name']
        last_name = request.form['last_name']
        phone = request.form['phone']
        # Register new user
        if username not in users:
            users[username] = {
                'password': password,
                'email': email,
                'first_name': first_name,
                'last_name': last_name,
                'phone': phone
            }
            return redirect(url_for('login'))
        else:
            return 'Username already exists, please choose another one.'
    return render_template('signup.html')

@app.route('/forgot_password', methods=['GET', 'POST'])
def forgot_password():
    if request.method == 'POST':
        email = request.form['email']
        # Handle password reset logic here
        return redirect(url_for('login'))
    return render_template('forgot_password.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if 'username' not in session:
        return redirect(url_for('login'))
    if request.method == 'POST':
        try:
            Age = int(request.form.get('Age', 0))
            Gender = int(request.form.get('Gender', 0))
            Total_Bilirubin = float(request.form.get('Total_Bilirubin', 0))
            Alkaline_Phosphotase = int(request.form.get('Alkaline_Phosphotase', 0))
            Alamine_Aminotransferase = int(request.form.get('Alamine_Aminotransferase', 0))
            Aspartate_Aminotransferase = int(request.form.get('Aspartate_Aminotransferase', 0))
            Total_Protiens = float(request.form.get('Total_Protiens', 0))
            Albumin = float(request.form.get('Albumin', 0))
            Albumin_and_Globulin_Ratio = float(request.form.get('Albumin_and_Globulin_Ratio', 0))

            feature_names = ["Age", "Gender", "Total_Bilirubin", "Alkaline_Phosphotase",
                            "Alamine_Aminotransferase", "Aspartate_Aminotransferase",
                            "Total_Protiens", "Albumin", "Albumin_and_Globulin_Ratio"]

            values = np.array([[Age, Gender, Total_Bilirubin, Alkaline_Phosphotase,
                                Alamine_Aminotransferase, Aspartate_Aminotransferase,
                                Total_Protiens, Albumin, Albumin_and_Globulin_Ratio]])

            input_df = pd.DataFrame(values, columns=feature_names)

            prediction = model.predict(input_df)

            return render_template('result.html', prediction=prediction[0])

        except Exception as e:
            return f"Error occurred: {str(e)}"
    return render_template('predict.html')



@app.route('/profile', methods=['GET'])
def profile():
    if 'username' not in session:
        return redirect(url_for('login'))
    user = users.get(session['username'])
    return render_template('profile.html', user=user)

@app.route('/edit_profile', methods=['GET', 'POST'])
def edit_profile():
    if 'username' not in session:
        return redirect(url_for('login'))
    if request.method == 'POST':
        username = session['username']
        user = users[username]
        user['email'] = request.form['email']
        user['first_name'] = request.form['first_name']
        user['last_name'] = request.form['last_name']
        user['phone'] = request.form['phone']
        return redirect(url_for('profile'))
    user = users.get(session['username'])
    return render_template('edit_profile.html', user=user)

@app.route('/logout')
def logout():
    session.pop('username', None)
    return redirect(url_for('login'))

@app.route('/consult_doctor')
def consult_doctor():
    return render_template('consult_doctor.html')


if __name__ == "__main__":
    app.run(debug=True)
