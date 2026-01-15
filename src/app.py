'''import numpy as np
def prepare_input(name, year, month, person_to_id):
    if name not in person_to_id:
        raise ValueError("Unknown person")

    person_id = person_to_id[name]
    return np.array([[person_id, year, month]])
X_input = prepare_input("Asmi", 2024, 6, person_to_id)
prediction = model.predict(X_input)

print("Predicted expenditure:", prediction[0])'''



from flask import Flask, request, jsonify
import numpy as np
import pickle
from random_forest import RandomForestRegressor


app = Flask(__name__)



with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("person_to_id.pkl", "rb") as f:
    person_to_id = pickle.load(f)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    name = data["name"]
    year = int(data["year"])
    month = int(data["month"])

    person_id = person_to_id[name]
    X_input = np.array([[person_id, year, month]])

    prediction = model.predict(X_input)

    return jsonify({
        "predicted_expenditure": float(prediction[0])
    })

if __name__ == "__main__":
    app.run(debug=True)

