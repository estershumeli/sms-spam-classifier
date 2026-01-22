# run.py
from src.data_loader import DataLoader
from src.model_trainer import ModelTrainer
from src.evaluator import Evaluator


def main():
    # 1️⃣ Load data
    loader = DataLoader("data/SMSSpamCollection")  # your file
    X, y = loader.load_data()
    print(f"Dataset loaded: {len(X)} messages")

    # 2️⃣ Train models
    trainer = ModelTrainer()
    trainer.prepare_data(X, y)  # split + TF-IDF
    trainer.train_all_models()  # train NB, LR, SVM

    # 3️⃣ Get predictions on test set
    predictions = {
        "Naive Bayes": trainer.get_test_predictions("Naive Bayes"),
        "Logistic Regression": trainer.get_test_predictions("Logistic Regression"),
        "SVM": trainer.get_test_predictions("SVM")
    }

    # 4️⃣ Evaluate all models
    evaluator = Evaluator()
    evaluator.evaluate_all_models(trainer.y_test, predictions)

    # 5️⃣ Print comparison table
    evaluator.print_comparison_table()

    # 6️⃣ Print best model by accuracy
    best_model, best_score = evaluator.get_best_model(metric="accuracy")
    print(f"\n🏆 Best model: {best_model} with accuracy {best_score:.4f}")


if __name__ == "__main__":
    main()
