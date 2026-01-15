import csv
import numpy as np

def load_data(csvpath):
    person_to_id = {}
    X = []
    y = []
    current_id = 0

    with open(csvpath, "r") as f:
        reader = csv.DictReader(f)

        for row in reader:
            name = row["name"]

            if name not in person_to_id:
                person_to_id[name] = current_id
                current_id += 1

            person_id = person_to_id[name]
            year = int(row["year"])
            month = int(row["month"])
            expenditure = float(row["expenditure"])

            X.append([person_id, year, month])
            y.append(expenditure)

    return np.array(X, dtype=float), np.array(y, dtype=float), person_to_id
