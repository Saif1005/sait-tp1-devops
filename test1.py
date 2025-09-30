from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
from abc import ABC, abstractmethod
from sklearn.svm import SVC  # Import SVC from sklearn.svm



class DataLoader:
    def load_data(self):
        return [
            ("Win a free iPhone now", 1),
            ("Your invoice is attached", 0),
            ("Congratulations! You've won", 1),
            ("Meeting at 10am tomorrow", 0),
            ("Claim your prize today", 1),
            ("Lunch with client", 0)
        ]


class Vectorizer:
    def __init__(self):
        self.vectorizer = CountVectorizer()

    def fit_transform(self, data):
        return self.vectorizer.fit_transform(data)

    def transform(self, data):
        return self.vectorizer.transform(data)


class IModel(ABC):
    @abstractmethod
    def train(self, X_train, y_train):
        pass

    @abstractmethod
    def predict(self, X_test):
        pass


class LogisticModel(IModel):
    def __init__(self):
        self.model = LogisticRegression()

    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def predict(self, X_test):
        return self.model.predict(X_test)


class NaiveBayesModel(IModel):
    def __init__(self):
        self.model = MultinomialNB()

    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def predict(self, X_test):
        return self.model.predict(X_test)


class Evaluator:
    @staticmethod
    def evaluate(y_true, y_pred):
        return accuracy_score(y_true, y_pred)

#ajouter la classe SVMModel
class SVMModel(IModel):
    def __init__(self):
        self.model = SVC()  # Import SVC from sklearn.svm

    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def predict(self, X_test):
        return self.model.predict(X_test)


class SpamPipeline:
    def __init__(self, model):
        self.data_loader = DataLoader()
        self.vectorizer = Vectorizer()
        self.model = NaiveBayesModel()
        self.evaluator = Evaluator()

    def run(self):
        data = self.data_loader.load_data()
        X = [x[0] for x in data]
        y = [x[1] for x in data]
        X_vect = self.vectorizer.fit_transform(X)
        X_train, X_test, y_train, y_test = train_test_split(X_vect, y, test_size=0.33, random_state=42)
        self.model.train(X_train, y_train)
      
        y_pred = self.model.predict(X_test)
        accuracy = self.evaluator.evaluate(y_test, y_pred)
        print(f"Model Accuracy: {accuracy}")





if __name__ == "__main__":

    pipeline = SpamPipeline(model=None)
    pipeline.run()




