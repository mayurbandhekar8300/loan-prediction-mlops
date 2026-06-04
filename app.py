from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

model = joblib.load("model/model.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    age = int(request.form['age'])
    income = int(request.form['income'])
    credit_score = int(request.form['credit_score'])
    loan_amount = int(request.form['loan_amount'])
    loan_term = int(request.form['loan_term'])

    prediction = model.predict(
        [[age, income, credit_score, loan_amount, loan_term]]
    )[0]

    result = "Loan Approved" if prediction == 1 else "Loan Rejected"

    return render_template('index.html', prediction_text=result)

if __name__ == '__main__':
    app.run(host="0.0.0.0", port = 5000)