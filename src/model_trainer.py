from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from src.data_loader import DataLoader


class ModelTrainer:
    """
    Handles TF-IDF vectorization and training of multiple classification models.
    """

    def __init__(self, test_size=0.2, random_state=42):
        """
        Initialize the ModelTrainer with TF-IDF vectorizer and ML models.

        :param test_size: float, proportion of data to use for testing
        :param random_state: int, for reproducibility
        """
        # TF-IDF Vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=3000,  # Limit to top 3000 features
            min_df=2,  # Ignore terms that appear in less than 2 documents
            max_df=0.8,  # Ignore terms that appear in more than 80% of documents
            ngram_range=(1, 2)  # Use unigrams and bigrams
        )

        # Three models to compare
        self.models = {
            "Naive Bayes": MultinomialNB(),
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
            "SVM": SVC(kernel='linear', random_state=random_state)
        }

        self.test_size = test_size
        self.random_state = random_state

        # Store transformed data
        self.X_train_tfidf = None
        self.X_test_tfidf = None
        self.y_train = None
        self.y_test = None

    def prepare_data(self, X, y):
        """
        Split data into train/test sets and apply TF-IDF transformation.

        :param X: pd.Series, text messages
        :param y: pd.Series, labels (0=ham, 1=spam)
        """
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y  # Maintain class distribution
        )

        # Apply TF-IDF transformation
        self.X_train_tfidf = self.vectorizer.fit_transform(X_train)
        self.X_test_tfidf = self.vectorizer.transform(X_test)

        self.y_train = y_train
        self.y_test = y_test

        print(f"✅ Data prepared!")
        print(f"Training samples: {len(X_train)}")
        print(f"Testing samples: {len(X_test)}")
        print(f"TF-IDF features: {self.X_train_tfidf.shape[1]}")

    def train_all_models(self):
        """
        Train all models on the training data.
        """
        if self.X_train_tfidf is None:
            raise ValueError("❌ Please run prepare_data() first!")

        print("\n🔄 Training models...")
        for name, model in self.models.items():
            print(f"  Training {name}...", end=" ")
            model.fit(self.X_train_tfidf, self.y_train)
            print("✅")

        print("\n🎉 All models trained successfully!")

    def predict(self, model_name, texts):
        """
        Make predictions on new text data.

        :param model_name: str, name of the model to use
        :param texts: list or pd.Series, text messages to classify
        :return: array of predictions (0=ham, 1=spam)
        """
        if model_name not in self.models:
            raise ValueError(f"❌ Model '{model_name}' not found!")

        # Transform text to TF-IDF
        X_vec = self.vectorizer.transform(texts)

        # Make predictions
        return self.models[model_name].predict(X_vec)

    def get_test_predictions(self, model_name):
        """
        Get predictions on the test set for a specific model.

        :param model_name: str, name of the model
        :return: array of predictions
        """
        if self.X_test_tfidf is None:
            raise ValueError("❌ Please run prepare_data() first!")

        if model_name not in self.models:
            raise ValueError(f"❌ Model '{model_name}' not found!")

        return self.models[model_name].predict(self.X_test_tfidf)