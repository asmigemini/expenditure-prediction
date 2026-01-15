import numpy as np

class TreeNode:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value


class DecisionTree:
    def __init__(self, max_depth=5, min_samples=2):
        self.max_depth = max_depth
        self.min_samples = min_samples
        self.root = None


    def _variance(self, y):
        mean = np.mean(y)
        return np.mean((y - mean) ** 2)


    def _best_split(self, X, y, feature_indices):
        best_feature = None
        best_threshold = None
        best_score = float("inf")

        for feature in feature_indices:
            thresholds = np.unique(X[:, feature])

            for threshold in thresholds:
                left_mask = X[:, feature] <= threshold
                right_mask = X[:, feature] > threshold

                if left_mask.sum() == 0 or right_mask.sum() == 0:
                    continue

                left_var = self._variance(y[left_mask])
                right_var = self._variance(y[right_mask])
                n = len(y)
                score = ((left_mask.sum() / n) * left_var +(right_mask.sum() / n) * right_var)


                if score < best_score:
                    best_score = score
                    best_feature = feature
                    best_threshold = threshold

        return best_feature, best_threshold


    def build_tree(self, X, y, depth, feature_indices):
        if (
            depth >= self.max_depth or
            len(y) <= self.min_samples or
            len(np.unique(y)) == 1
        ):
            return TreeNode(value=np.mean(y))

        feature, threshold = self._best_split(X, y, feature_indices)

        if feature is None:
            return TreeNode(value=np.mean(y))

        left_mask = X[:, feature] <= threshold
        right_mask = X[:, feature] > threshold

        left_child = self.build_tree(
            X[left_mask], y[left_mask], depth + 1, feature_indices
        )
        right_child = self.build_tree(
            X[right_mask], y[right_mask], depth + 1, feature_indices
        )

        return TreeNode(
            feature=feature,
            threshold=threshold,
            left=left_child,
            right=right_child
        )


    def train(self, X, y, feature_indices):
        self.root = self.build_tree(X, y, depth=0, feature_indices=feature_indices)
        print("Tree trained. Root value:", self.root.value)



    def _predict_row(self, node, row):
        if node.value is not None:
            return node.value

        if row[node.feature] <= node.threshold:
            return self._predict_row(node.left, row)
        else:
            return self._predict_row(node.right, row)


    def predict(self, X):
        return np.array([self._predict_row(self.root, row) for row in X])
