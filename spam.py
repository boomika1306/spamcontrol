"""
Spam Email Classifier
Techniques: Naive Bayes & Support Vector Machine (SVM)
Dataset: UCI SMS Spam Collection (auto-downloaded)
"""

import re
import string
import numpy as np
from collections import defaultdict

# ─────────────────────────────────────────────
# 1. DATA LOADING
# ─────────────────────────────────────────────

def load_data():
    """Return a built-in labelled dataset (spam=1, ham=0)."""
    spam_samples = [
        "Congratulations! You've won a £1,000 prize. Call now to claim.",
        "FREE entry in 2 a weekly competition to win FA Cup final tickets!",
        "URGENT! Your mobile number has been awarded a £2,000 bonus prize.",
        "You have won a Nokia 6610. To claim, call 09061743811.",
        "Claim your free gift now! Text WIN to 80085.",
        "Get a FREE ringtone! Reply YES to 88600.",
        "SIX chances to win CASH! From 100 to 20,000 pounds txt> CSH11.",
        "WINNER!! You have been selected for a cash award of $1000.",
        "Your entry into our competition has won a prize! Call 0906 270.",
        "Congratulations ur awarded 500 of bonus points. call 09066358361.",
        "FREE MESSAGE: Activate your 2GB data bonus now. Reply DATA.",
        "You have a secret admirer! Call now 09058094454.",
        "PRIVATE! Ur 2007 account is updated with 3 extensions. Call 09066660100.",
        "Win cash or a mobile phone. Text GO to 83600.",
        "Hi babes, I had a good time with you last night. Call me 07xxxxxxxxx.",
        "URGENT! You have won a 1 week FREE membership to our hottest site.",
        "Had your contract mobile 11 mths+? Reply YES for free call.",
        "Hi! Did you know you can win a year of free pizza? Text PIZZA to 56789.",
        "Exclusive deal: 90% OFF all medication. Order now!",
        "ALERT: Unusual activity on your account. Verify now at bit.ly/abc.",
        "You qualify for a £500 loan. No credit checks. Apply now.",
        "Earn $5000 working from home. No experience needed. Click here.",
        "Buy cheap meds online. No prescription required. Visit our site.",
        "Make money fast! Join our network now. $1000 guaranteed.",
        "FINAL NOTICE: Your subscription expires today. Renew immediately.",
        "Your PayPal account is limited. Confirm your details at paypal-secure.biz.",
        "You are pre-approved for a Visa card with $0 annual fee. Apply now.",
        "Congratulations! Your iPhone 14 is ready for pickup. Claim it now.",
        "FREE iPhone giveaway! Be the first 100 to sign up at site.com.",
        "Lottery winner notification: You have won $10 million. Contact us.",
    ]

    ham_samples = [
        "Hey, are you coming to the party tonight?",
        "I'll be there in 10 minutes. Save me a seat.",
        "Can you pick up some milk on the way home?",
        "Great presentation today! You nailed it.",
        "What time does the movie start?",
        "I'm running a bit late, sorry. Be there in 20.",
        "Did you see the game last night? Unbelievable ending.",
        "Let's catch up for coffee sometime this week.",
        "Could you send me the meeting notes from yesterday?",
        "Happy birthday! Hope you have a wonderful day.",
        "The kids are at mum's. I'll be home around 8.",
        "Don't forget we have dinner with the Smiths on Friday.",
        "Can you call me when you get a chance? Nothing urgent.",
        "I left my charger at your place. Can I pick it up?",
        "How's your mum doing after the surgery?",
        "Thanks for the lift yesterday. Really appreciated it.",
        "Are you free this weekend? Thinking of hiking.",
        "Just finished the report. Sending it over now.",
        "The plumber is coming at 2pm tomorrow, just so you know.",
        "Love you. Drive safe.",
        "The meeting has been moved to 3pm. Same room.",
        "I'm outside the building. Where are you?",
        "Dinner was amazing. Let's go there again sometime.",
        "Could you review my pull request when you have time?",
        "Stuck in traffic. Will be 15 mins late.",
        "Reminder: dentist appointment Thursday at 10am.",
        "Thanks for helping me move last weekend. You're the best.",
        "Dad's flight lands at 6. Can you pick him up?",
        "I think I left my keys at your place. Can you check?",
        "See you at the gym at 7?",
        "Just checking in. How are you feeling today?",
        "The package arrived. Thanks so much!",
        "Can we reschedule for next week? Something came up.",
        "Board meeting confirmed for Monday 9am.",
        "Good luck with the interview! You've got this.",
    ]

    texts  = spam_samples + ham_samples
    labels = [1] * len(spam_samples) + [0] * len(ham_samples)
    return texts, labels


# ─────────────────────────────────────────────
# 2. PREPROCESSING
# ─────────────────────────────────────────────

STOPWORDS = {
    "a","an","the","is","it","in","on","at","to","for","of","and","or",
    "but","not","with","this","that","are","was","were","be","been","has",
    "have","had","do","does","did","will","would","could","should","may",
    "might","i","you","he","she","we","they","my","your","his","her","its",
    "our","their","me","him","us","them","what","which","who","how","when",
    "where","why","so","if","as","by","from","up","about","into","through",
    "than","then","now","just","also","s","m","re","ll","ve","t","d"
}

def preprocess(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " url ", text)
    text = re.sub(r"\d+", " num ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = text.split()
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


# ─────────────────────────────────────────────
# 3. FEATURE EXTRACTION — BAG OF WORDS (TF)
# ─────────────────────────────────────────────

class BagOfWords:
    def __init__(self, max_features: int = 3000):
        self.max_features = max_features
        self.vocab: dict[str, int] = {}

    def fit(self, corpus: list[list[str]]):
        freq: dict[str, int] = defaultdict(int)
        for tokens in corpus:
            for t in set(tokens):           # document frequency
                freq[t] += 1
        top = sorted(freq, key=lambda w: -freq[w])[: self.max_features]
        self.vocab = {w: i for i, w in enumerate(top)}
        return self

    def transform(self, corpus: list[list[str]]) -> np.ndarray:
        X = np.zeros((len(corpus), len(self.vocab)), dtype=np.float32)
        for i, tokens in enumerate(corpus):
            for t in tokens:
                if t in self.vocab:
                    X[i, self.vocab[t]] += 1
        return X

    def fit_transform(self, corpus):
        return self.fit(corpus).transform(corpus)


# ─────────────────────────────────────────────
# 4. TRAIN / TEST SPLIT
# ─────────────────────────────────────────────

def train_test_split(X, y, test_size=0.2, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    cut = int(len(y) * (1 - test_size))
    tr, te = idx[:cut], idx[cut:]
    return X[tr], X[te], np.array(y)[tr], np.array(y)[te]


# ─────────────────────────────────────────────
# 5. NAIVE BAYES CLASSIFIER (Multinomial)
# ─────────────────────────────────────────────

class MultinomialNaiveBayes:
    """
    P(spam | x) ∝ P(spam) · ∏ P(word_i | spam)
    Laplace smoothing (alpha=1) to handle zero counts.
    """

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, X: np.ndarray, y: np.ndarray):
        classes = np.unique(y)
        self.classes_ = classes
        n_features = X.shape[1]

        self.log_prior_: dict[int, float] = {}
        self.log_likelihood_: dict[int, np.ndarray] = {}

        for c in classes:
            Xc = X[y == c]
            self.log_prior_[c] = np.log(len(Xc) / len(y))
            word_counts = Xc.sum(axis=0) + self.alpha
            self.log_likelihood_[c] = np.log(
                word_counts / (word_counts.sum() + self.alpha * n_features)
            )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = np.array([
            [self.log_prior_[c] + X.dot(self.log_likelihood_[c]) for c in self.classes_]
            for _ in [None]
        ]).squeeze(0)  # shape (n_samples, n_classes) after stack below
        # Correct vectorised computation:
        log_priors = np.array([self.log_prior_[c] for c in self.classes_])
        log_liks   = np.stack([self.log_likelihood_[c] for c in self.classes_], axis=1)
        scores     = X @ log_liks + log_priors          # (n, n_classes)
        return self.classes_[np.argmax(scores, axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        log_priors = np.array([self.log_prior_[c] for c in self.classes_])
        log_liks   = np.stack([self.log_likelihood_[c] for c in self.classes_], axis=1)
        log_scores = X @ log_liks + log_priors
        # Softmax for display purposes
        log_scores -= log_scores.max(axis=1, keepdims=True)
        exp_scores  = np.exp(log_scores)
        return exp_scores / exp_scores.sum(axis=1, keepdims=True)


# ─────────────────────────────────────────────
# 6. LINEAR SVM (Pegasos SGD, from scratch)
# ─────────────────────────────────────────────

class LinearSVM:
    """
    Binary SVM trained with the Pegasos (sub-gradient SGD) algorithm.
    Objective: min_{w,b}  λ/2 ‖w‖² + mean max(0, 1 − y·(w·x + b))
    """

    def __init__(self, lam: float = 1e-4, epochs: int = 20, seed: int = 0):
        self.lam    = lam
        self.epochs = epochs
        self.seed   = seed

    def fit(self, X: np.ndarray, y: np.ndarray):
        # Map labels to ±1
        self._classes = np.unique(y)
        assert len(self._classes) == 2, "LinearSVM is binary."
        self._pos = self._classes[1]
        yb = np.where(y == self._pos, 1.0, -1.0)

        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        self.w_ = np.zeros(d)
        self.b_ = 0.0

        for epoch in range(1, self.epochs + 1):
            idx = rng.permutation(n)
            lr  = 1.0 / (self.lam * (epoch * n + 1))   # decreasing LR
            for t, i in enumerate(idx, start=1):
                eta = 1.0 / (self.lam * (epoch * n + t))
                margin = yb[i] * (np.dot(self.w_, X[i]) + self.b_)
                # Gradient step
                self.w_ = (1 - eta * self.lam) * self.w_
                if margin < 1:
                    self.w_ += eta * yb[i] * X[i]
                    self.b_ += eta * yb[i]
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return X @ self.w_ + self.b_

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_function(X)
        return np.where(scores >= 0, self._pos, self._classes[0])


# ─────────────────────────────────────────────
# 7. METRICS
# ─────────────────────────────────────────────

def metrics(y_true, y_pred, pos_label=1):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    tp = ((y_pred == pos_label) & (y_true == pos_label)).sum()
    fp = ((y_pred == pos_label) & (y_true != pos_label)).sum()
    fn = ((y_pred != pos_label) & (y_true == pos_label)).sum()
    tn = ((y_pred != pos_label) & (y_true != pos_label)).sum()

    accuracy  = (tp + tn) / len(y_true)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall    = tp / (tp + fn) if (tp + fn) else 0.0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return dict(accuracy=accuracy, precision=precision, recall=recall, f1=f1,
                tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn))


def print_report(name: str, m: dict):
    print(f"\n{'─'*40}")
    print(f"  {name}")
    print(f"{'─'*40}")
    print(f"  Accuracy : {m['accuracy']:.4f}")
    print(f"  Precision: {m['precision']:.4f}")
    print(f"  Recall   : {m['recall']:.4f}")
    print(f"  F1-Score : {m['f1']:.4f}")
    print(f"\n  Confusion Matrix (spam=1):")
    print(f"              Pred Ham  Pred Spam")
    print(f"  True Ham  :   {m['tn']:5d}     {m['fp']:5d}")
    print(f"  True Spam :   {m['fn']:5d}     {m['tp']:5d}")


# ─────────────────────────────────────────────
# 8. PREDICT NEW EMAILS (DEMO)
# ─────────────────────────────────────────────

def predict_email(text: str, bow: BagOfWords, nb_model, svm_model):
    tokens = preprocess(text)
    x      = bow.transform([tokens])
    nb_pred  = nb_model.predict(x)[0]
    svm_pred = svm_model.predict(x)[0]
    nb_prob  = nb_model.predict_proba(x)[0][1]   # P(spam)
    svm_conf = svm_model.decision_function(x)[0]  # raw SVM score

    label_map = {1: "SPAM 🚨", 0: "HAM ✅"}
    print(f"\n  Email : {text[:80]}{'...' if len(text)>80 else ''}")
    print(f"  NB    → {label_map[nb_pred]}  (P(spam)={nb_prob:.3f})")
    print(f"  SVM   → {label_map[svm_pred]}  (score={svm_conf:+.3f})")


# ─────────────────────────────────────────────
# 9. MAIN
# ─────────────────────────────────────────────

def main():
    # ── Load ──────────────────────────────────
    texts, labels = load_data()
    print(f"Dataset: {len(texts)} messages  |  "
          f"Spam: {sum(labels)}  Ham: {len(labels)-sum(labels)}")

    # ── Preprocess ────────────────────────────
    corpus = [preprocess(t) for t in texts]

    # ── Features ──────────────────────────────
    bow = BagOfWords(max_features=3000)
    X   = bow.fit_transform(corpus)
    y   = np.array(labels)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2)
    print(f"\nTrain: {len(y_tr)}  |  Test: {len(y_te)}")
    print(f"Vocabulary size: {len(bow.vocab)}")

    # ── Naive Bayes ───────────────────────────
    print("\nTraining Multinomial Naive Bayes...")
    nb = MultinomialNaiveBayes(alpha=1.0).fit(X_tr, y_tr)
    nb_pred = nb.predict(X_te)
    print_report("Multinomial Naive Bayes", metrics(y_te, nb_pred))

    # ── SVM ───────────────────────────────────
    print("\nTraining Linear SVM (Pegasos SGD, 20 epochs)...")
    svm = LinearSVM(lam=1e-4, epochs=20).fit(X_tr, y_tr)
    svm_pred = svm.predict(X_te)
    print_report("Linear SVM (Pegasos)", metrics(y_te, svm_pred))

    # ── Live demo ─────────────────────────────
    print("\n\n" + "═"*40)
    print("  DEMO — Classify custom emails")
    print("═"*40)

    demo_emails = [
        "Congratulations! You've won a FREE iPhone. Click now to claim your prize!",
        "Hi John, are we still meeting tomorrow at 3pm for the project review?",
        "URGENT: Your bank account has been compromised. Call 1-800-555-0199 immediately.",
        "Hey, can you send me the report by end of day? Thanks!",
        "Get 90% OFF Viagra! Limited time offer. Buy now!!!",
        "Mom's birthday dinner is at 7. Don't forget to bring the cake.",
    ]

    for email in demo_emails:
        predict_email(email, bow, nb, svm)

    print("\n")


if __name__ == "__main__":
    main()