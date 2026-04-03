import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import pickle

# Load dataset
df = pd.read_csv("heart.csv")

# Convert categorical columns
df = pd.get_dummies(df, drop_first=True)

# Convert target to binary (0 = No disease, 1 = Disease)
df['num'] = df['num'].apply(lambda x: 1 if x > 0 else 0)

# Split features and target
X = df.drop("num", axis=1)
y = df["num"]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
dt_model = DecisionTreeClassifier()
dt_model.fit(X_train, y_train)

print(X.columns)


# Accuracy
pred = dt_model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))

# Save model
pickle.dump(dt_model, open("heart_model.pkl", "wb"))
