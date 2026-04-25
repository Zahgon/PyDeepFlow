import numpy as np
from itertools import product
from pydeepflow.cross_validator import CrossValidator


class GridSearchCV:
    def __init__(self, model_class, param_grid, scoring='accuracy', cv=3):
        """
        Initializes the GridSearchCV class.

        Parameters:
            model_class: The model class to be used for fitting.
            param_grid (dict): Dictionary with parameters names as keys and lists of parameter settings to try as values.
            scoring (str): Scoring method to evaluate the model. Options are 'accuracy', 'loss', etc.
            cv (int): Number of cross-validation folds.
        """
        self.model_class = model_class
        self.param_grid = param_grid
        self.scoring = scoring
        self.cv = cv
        self.best_params = None
        self.best_score = -np.inf

    def _get_score(self, results):
        """
        Extract the scoring metric from the model's evaluation results.

        Parameters:
            results (dict): Evaluation results returned by the model.

        Returns:
            float: The computed score for the specified scoring metric.
        """
        pass

    def fit(self, X, y):
        """
        Fit the model with the best hyperparameters using Grid Search.

        Parameters:
            X (array-like): Feature data.
            y (array-like): Target data.
        """
        pass
