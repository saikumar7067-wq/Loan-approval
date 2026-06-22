import pandas as pd
data={
    "Income":[3,4,5,7,8,9,10,11,12,13,15,17],
    "CreditScore":[500,550,580,620,650,680,700,720,750,770,790,800],
    "Approved":[0,0,0,0,1,1,1,1,1,1,1,1]
}
df = pd.DataFrame(data)
print(df)

X = df[["Income","CreditScore"]]
y = df["Approved"]

from sklearn.model_selection import train_test_split

X_train,X_test,y_train,y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

from sklearn.linear_model import LogisticRegression

model = LogisticRegression()

model.fit(
    X_train,
    y_train
)

new_customer = pd.DataFrame({
    "Income":[9],
    "CreditScore":[680]
})

prediction = model.predict(
    new_customer
)

print()
if prediction[0] == 1:
    print("Loan Approved")
else:
    print("Loan Rejected")
