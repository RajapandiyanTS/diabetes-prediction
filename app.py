from flask import Flask, render_template, request
import pickle
import numpy as np

# Create Flask app
app = Flask(__name__)

# Load trained model
model = pickle.load(open("model/diabetes_model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    # Get input values from form
    values = [
        float(request.form["pregnancies"]),
        float(request.form["glucose"]),
        float(request.form["bloodpressure"]),
        float(request.form["skinthickness"]),
        float(request.form["insulin"]),
        float(request.form["bmi"]),
        float(request.form["dpf"]),
        float(request.form["age"])
    ]

    final_input = np.array(values).reshape(1, -1)
    prediction = model.predict(final_input)

    result = "Diabetes Detected" if prediction[0] == 1 else "No Diabetes"

    return render_template("index.html", prediction_text=result)

if __name__ == "__main__":
    app.run(debug=True)
