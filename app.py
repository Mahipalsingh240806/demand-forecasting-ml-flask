from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# =====================
# Load Model
# =====================

model = joblib.load("model_main_project.pkl")

# =====================
# Load Encoders
# =====================

Store_ID_encoder = joblib.load("Store_ID_encoder.pkl")
Product_ID_encoder = joblib.load("Product_ID_encoder.pkl")
Category_encoder = joblib.load("Category_encoder.pkl")
Region_encoder = joblib.load("Region_encoder.pkl")
Weather_Condition_encoder = joblib.load("Weather_Condition_encoder.pkl")
Seasonality_encoder = joblib.load("Seasonality_encoder.pkl")

# =====================
# Home Page
# =====================

@app.route("/")
def home():

    return render_template(
        "index.html",

        stores=Store_ID_encoder.classes_,
        products=Product_ID_encoder.classes_,
        categories=Category_encoder.classes_,
        regions=Region_encoder.classes_,
        weathers=Weather_Condition_encoder.classes_,
        seasons=Seasonality_encoder.classes_,

        prediction=None
    )

# =====================
# Prediction
# =====================

@app.route("/predict", methods=["POST"])
def predict():

    store = Store_ID_encoder.transform(
        [request.form["store"]]
    )[0]

    product = Product_ID_encoder.transform(
        [request.form["product"]]
    )[0]

    category = Category_encoder.transform(
        [request.form["category"]]
    )[0]

    region = Region_encoder.transform(
        [request.form["region"]]
    )[0]

    inventory = float(request.form["inventory"])

    units_sold = float(request.form["units_sold"])

    units_ordered = float(request.form["units_ordered"])

    price = float(request.form["price"])

    discount = float(request.form["discount"])

    weather = Weather_Condition_encoder.transform(
        [request.form["weather"]]
    )[0]

    promotion = int(request.form["promotion"])

    competitor = float(request.form["competitor"])

    seasonality = Seasonality_encoder.transform(
        [request.form["seasonality"]]
    )[0]

    epidemic = int(request.form["epidemic"])

    year = int(request.form["year"])

    month = int(request.form["month"])

    day = int(request.form["day"])

    features = np.array([[

        store,
        product,
        category,
        region,
        inventory,
        units_sold,
        units_ordered,
        price,
        discount,
        weather,
        promotion,
        competitor,
        seasonality,
        epidemic,
        year,
        month,
        day

    ]])

    prediction = model.predict(features)[0]

    return render_template(
        "index.html",

        prediction=round(prediction,2),

        stores=Store_ID_encoder.classes_,
        products=Product_ID_encoder.classes_,
        categories=Category_encoder.classes_,
        regions=Region_encoder.classes_,
        weathers=Weather_Condition_encoder.classes_,
        seasons=Seasonality_encoder.classes_
    )

# =====================
# Run Flask
# =====================

if __name__ == "__main__":
    app.run(debug=True)