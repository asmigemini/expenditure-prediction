import pickle
from data_loader import load_data
from random_forest import RandomForestRegressor

X, y, person_to_id = load_data("expenditure/data/expenses.csv")

model = RandomForestRegressor(
    n_trees=50,
    max_depth=20,
    min_samples=2,
    max_features=3
)

model.train(X, y)

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)


with open("person_to_id.pkl", "wb") as f:
    pickle.dump(person_to_id, f)

print("Model and mapping saved successfully")
