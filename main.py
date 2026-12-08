import pandas as pd
import numpy as np
import time
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score, confusion_matrix
import seaborn as sns

best = 8
df = pd.read_csv("Video_Games.csv")
df['User_Score'] = pd.to_numeric(df['User_Score'], errors='coerce')
df = df.dropna()

def count_value(values, value):
    count = 0
    for v in values:
        if v == value:
            count += 1
        elif count > 0:
            break
    return count

def find_most_frequent(values, all_v, exclude):
    max_c = 0
    value = None

    for val in all_v:
        if val == exclude or val == "nan":
            continue

        count = count_value(values, val)

        if count > max_c:
            max_c = count
            value = val

    return value, max_c

def sales_category(x):
    if x < 0.5:
        return 'low'
    elif x < 1.5:
        return 'medium'
    elif x < 4:
        return 'high'
    else:
        return 'top'

df['sales_category'] = df['Global_Sales'].apply(sales_category)

values = [str(x) for x in df['sales_category'].values]
values.sort()
size = len(values)
all_v = set(values)

v, c = find_most_frequent(values, all_v, "")
print("Moda:", c / size)

X = df[['Platform', 'Year_of_Release', 'Genre', 'Critic_Score', "User_Score", "User_Count", "Critic_Count"]]
y = df['sales_category']
X = pd.get_dummies(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0,
)

start = time.time()
model = DecisionTreeClassifier(criterion="gini", max_depth=6, random_state=0, class_weight='balanced')
model.fit(X_train, y_train)
end = time.time()
y_pred = model.predict(X_test)

cm = confusion_matrix(y_test, y_pred, labels=['low', 'medium', 'high', 'top'])
acc = accuracy_score(y_test, y_pred)
rec = recall_score(y_test, y_pred, average='macro')
print(f"Depth: 6, Accuracy: {acc:.4f}, Recall: {rec:.4f}, Time: {(end-start):.4f}")
print(cm)

plt.figure(figsize=(6,5))
sns.heatmap(cm, 
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=['low', 'medium', 'high', 'top'],
            yticklabels=['low', 'medium', 'high', 'top'])

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

depths = [2, 4, 6, 8, 10]

for d in depths:
    start = time.time()
    model = DecisionTreeClassifier(max_depth=d, random_state=0, class_weight='balanced')
    model.fit(X_train, y_train)
    end = time.time()
    acc = accuracy_score(y_test, model.predict(X_test))
    rec = recall_score(y_test, model.predict(X_test), average="macro")
    print(f"Depth: {d}, Accuracy: {acc:.4f}, Recall:{rec:.4f}, Time: {(end-start):.4f}")
    

start = time.time()
model = RandomForestClassifier(n_estimators=5, max_depth=best, random_state=0, class_weight='balanced')
model.fit(X_train, y_train)
end = time.time()
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
rec = recall_score(y_test, y_pred, average="macro")
print("Random Forest:")
print(f"Depth: {best}, Accuracy: {acc:.4f}, Recall: {rec:.4f}, Time: {(end-start):.4f}")

trees = [3, 5, 7, 10, 20, 30]
for t in trees:
    start = time.time()
    model = RandomForestClassifier(n_estimators=t, max_depth=best, random_state=0, class_weight='balanced')
    model.fit(X_train, y_train)
    end = time.time()
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred, average='macro')
    print(f"Trees: {t}, Accuracy: {acc:.4f}, Recall: {rec:.4f}, {(end-start):.4f}")