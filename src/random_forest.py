import random
import numpy as np
from decision_tree import DecisionTree

class RandomForestRegressor:
    def __init__(self, n_trees=10, max_depth=5, min_samples=2, max_features=None):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples = min_samples
        self.max_features = max_features
        self.trees = []

    def _bootstrap_sample(self, X, y):
        n_samples = len(X)
        indices = [random.randint(0, n_samples - 1) for _ in range(n_samples)]
        return X[indices], y[indices]

    def _get_random_features(self, n_features):
        if self.max_features is None:
            return list(range(n_features))
        return random.sample(range(n_features), self.max_features)

    def train(self, X, y):
        self.trees = []

        n_features = X.shape[1]

        for _ in range(self.n_trees):
            tree = DecisionTree(
                max_depth=self.max_depth,
                min_samples=self.min_samples
            )

            X_sample, y_sample = self._bootstrap_sample(X, y)
            feature_indices = self._get_random_features(n_features)

            tree.train(X_sample, y_sample, feature_indices)
            self.trees.append(tree)
        for i, tree in enumerate(self.trees):
            print(f"Tree {i} prediction:", tree.predict(X))


    def predict(self, X):
        tree_predictions = []

        for tree in self.trees:
            tree_predictions.append(tree.predict(X))

        return np.mean(tree_predictions, axis=0)
