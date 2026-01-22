from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import pandas as pd


class Evaluator:
    """
    Evaluates trained models and provides detailed performance metrics.
    """

    def __init__(self):
        """Initialize the Evaluator."""
        self.results = {}

    def evaluate(self, y_true, y_pred, model_name=None):
        """
        Evaluate a single model's predictions.

        :param y_true: array-like, true labels
        :param y_pred: array-like, predicted labels
        :param model_name: str, optional name for storing results
        :return: dict with accuracy, precision, recall, f1_score, confusion_matrix
        """
        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred),
            "recall": recall_score(y_true, y_pred),
            "f1_score": f1_score(y_true, y_pred),
            "confusion_matrix": confusion_matrix(y_true, y_pred)
        }

        # Store results if model name is provided
        if model_name:
            self.results[model_name] = metrics

        return metrics

    def evaluate_all_models(self, y_true, predictions_dict):
        """
        Evaluate multiple models at once.

        :param y_true: array-like, true labels
        :param predictions_dict: dict, {model_name: predictions}
        :return: dict with results for all models
        """
        print("\n📊 Evaluating all models...\n")

        for model_name, y_pred in predictions_dict.items():
            self.evaluate(y_true, y_pred, model_name)
            self._print_single_model_results(model_name)

        return self.results

    def _print_single_model_results(self, model_name):
        """
        Print formatted results for a single model.

        :param model_name: str, name of the model
        """
        metrics = self.results[model_name]

        print(f"{'=' * 50}")
        print(f"  {model_name}")
        print(f"{'=' * 50}")
        print(f"  Accuracy:  {metrics['accuracy']:.4f} ({metrics['accuracy'] * 100:.2f}%)")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1_score']:.4f}")
        print(f"\n  Confusion Matrix:")
        print(f"  {metrics['confusion_matrix']}")
        print()

    def get_comparison_table(self):
        """
        Create a comparison table of all evaluated models.

        :return: pd.DataFrame with comparison metrics
        """
        if not self.results:
            print("❌ No results to compare. Run evaluate_all_models() first.")
            return None

        comparison_data = []

        for model_name, metrics in self.results.items():
            comparison_data.append({
                "Model": model_name,
                "Accuracy": f"{metrics['accuracy']:.4f}",
                "Precision": f"{metrics['precision']:.4f}",
                "Recall": f"{metrics['recall']:.4f}",
                "F1-Score": f"{metrics['f1_score']:.4f}"
            })

        df = pd.DataFrame(comparison_data)
        return df

    def print_comparison_table(self):
        """
        Print a formatted comparison table.
        """
        df = self.get_comparison_table()

        if df is not None:
            print("\n" + "=" * 70)
            print("  MODEL COMPARISON")
            print("=" * 70)
            print(df.to_string(index=False))
            print("=" * 70 + "\n")

    def get_best_model(self, metric='accuracy'):
        """
        Find the best performing model based on a specific metric.

        :param metric: str, metric to use ('accuracy', 'precision', 'recall', 'f1_score')
        :return: tuple (best_model_name, best_score)
        """
        if not self.results:
            print("❌ No results available.")
            return None, None

        best_model = max(self.results.items(), key=lambda x: x[1][metric])

        print(f"\n🏆 Best model by {metric}: {best_model[0]}")
        print(f"   Score: {best_model[1][metric]:.4f}")

        return best_model[0], best_model[1][metric]

    def get_confusion_matrix(self, model_name):
        """
        Get confusion matrix for a specific model.

        :param model_name: str, name of the model
        :return: numpy array, confusion matrix
        """
        if model_name not in self.results:
            print(f"❌ Model '{model_name}' not found in results.")
            return None

        return self.results[model_name]['confusion_matrix']