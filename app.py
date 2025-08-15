from flask import Flask,request,render_template

import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("model.pkl")

@app.route("/")

def home():
    return render_template("index.html")


@app.route("/predict",methods = ["POST"])
def predict():
    bedRooms = int(request.form["Bedrooms"])
    crimeRate = float(request.form["Crime_Rate"])
    ageHouse = int(request.form["Age_of_House"])
    distance = float(request.form["Distance_to_CityCenter_km"])

    features = np.array([[crimeRate,bedRooms,ageHouse,distance]])
    prediction = model.predict(features)[0]

    return render_template("result.html",prediction=round(prediction,2))

if __name__ == "__main__":
    app.run(debug=True)
