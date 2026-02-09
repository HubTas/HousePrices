import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
import seaborn as sns

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
prices = pd.read_csv("sample_submission.csv")

train = train.merge(prices, on="Id", how="inner")


train_full = train.drop(columns=["Id"])
train_full = train_full.fillna(train_full.median(numeric_only=True))
train_full = pd.get_dummies(train_full, drop_first=True)

X_train_full = train_full.drop(columns=["SalePrice"])
y_train = train_full["SalePrice"]


rf = RandomForestRegressor(n_estimators=1000, random_state=0)
rf.fit(X_train_full, y_train)

importances = (
    pd.Series(rf.feature_importances_, index=X_train_full.columns)
    .sort_values(ascending=False)
)

top_features = importances.head(24).index


importances.head(35).plot(kind="barh",figsize=(8,12))
plt.xscale("log")
plt.title("Najważniejsze cechy")
plt.show()

print("Najwazniejsze cechy:")
print(importances.head(24))
# print(top_features)


test_full = test.drop(columns=["Id"])
test_full = test_full.fillna(test_full.median(numeric_only=True))
test_full = pd.get_dummies(test_full, drop_first=True)

X_train_full, test_full = X_train_full.align(
    test_full, join="left", axis=1, fill_value=0
)


X_train = X_train_full[top_features]
X_test = test_full[top_features]

# nie trzeba normalizowac bo decyzje sa progowe, np LotArea < 10000

final_model = RandomForestRegressor(n_estimators=1000, random_state=0)
final_model.fit(X_train, y_train)


train_pred = final_model.predict(X_train)

pd.DataFrame({
    "Id": train["Id"],
    "TruePrice": y_train,
    "PredictedPrice": train_pred
}).to_csv("train_predictions.csv", index=False)


test_pred = final_model.predict(X_test)

pd.DataFrame({
    "Id": test["Id"],
    "SalePrice": test_pred
}).to_csv("test_predictions.csv", index=False)




plt.scatter(y_train, train_pred, alpha=0.5)
plt.xlabel("Rzeczywista cena")
plt.ylabel("Przewidywana cena")
plt.title("Porownanie ceny rzeczywistej do przewidywanej")
plt.show()



# brak trendu wskazuje na poprawnosc modelu
# pod linia przeszacowanie, a nad linia niedoszacowanie
residuals = y_train - train_pred
plt.scatter(train_pred, residuals, alpha=0.5)
plt.axhline(0, color="red")
plt.xlabel("Przewidywana cena")
plt.ylabel("Reszta")
plt.title("Wykres reszt czastkowych")
plt.show()


# nie koniecznie cechy z najwyzszym wspolczynnikiem sa tymi najbardziej istotnymi co udowadnia ze randoforest nie jest liniowy
corr = (
    train_full[top_features.tolist() + ["SalePrice"]]
    .corr()#["SalePrice"]
    # .sort_values(ascending=False)
)

# heatmapa korelacji
plt.figure(figsize=(12, 10))
sns.heatmap(
    corr,
    cmap="coolwarm",
    center=0,
    # square=True
)
plt.title("Heatmapa korelacji Pearsona cech")
plt.show()

corr = (corr["SalePrice"].sort_values(ascending=False))

print("Korelacje Pearsona:")
print(corr)



# sprawdzenie cross-validation
scores = cross_val_score(
    final_model, X_train, y_train,
    cv=5, scoring="neg_root_mean_squared_error"
)
# cv=5 znaczy ze zbior dzielony jest na 5 czesci (1 testowy, reszta treningowe)
# scoring="neg_root_mean_squared_error" znaczy ze wieksze bledy beda podnosci wartosc bardziej znaczaco (karanie za bledy)

# o ile srednio myli sie model w przewidywaniu ceny
print("RMSE (CV):", -scores.mean())



# mierzy jak bardzo pogarsza sie model, losowo psujac dana ceche
perm = permutation_importance(
    final_model, X_train, y_train,
    n_repeats=10, random_state=0
)

pi = (
    pd.Series(perm.importances_mean, index=X_train.columns)
    .sort_values(ascending=False)
)

print("Najważniejsze cechy (Permutation Importance):")
print(pi.head(10))



# sprawdzenie ile przewidywane ceny dla zbioru testowego roznia sie od tych podanych
submission = pd.DataFrame({ "Id": train["Id"], "SalePrice": train_pred })

true_prices = prices.rename(columns={"SalePrice": "TruePrice"})
pred_prices = submission.rename(columns={"SalePrice": "PredictedPrice"})
comparison = true_prices.merge(pred_prices, on="Id", how="inner")

comparison["Difference"] = comparison["PredictedPrice"] - comparison["TruePrice"]
comparison["AbsDifference"] = comparison["Difference"].abs()
comparison["PctDifference"] = comparison["Difference"] / comparison["TruePrice"] * 100

pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)
print(comparison.head(10))


plt.figure(figsize=(6,6))
plt.scatter(comparison["TruePrice"], comparison["PredictedPrice"], alpha=0.5)
plt.plot(
    [comparison["TruePrice"].min(), comparison["TruePrice"].max()],
    [comparison["TruePrice"].min(), comparison["TruePrice"].max()],
    color="red"
)
plt.xlabel("Cena rzeczywista")
plt.ylabel("Cena przewidywana")
plt.title("Porownanie ceny rzeczywistej do przewidywanej")
plt.tight_layout()
plt.show()

plt.figure(figsize=(6,4))
plt.hist(comparison["Difference"], bins=40)
plt.axvline(0, color="red")
plt.xlabel("Różnica ceny (Predicted - True)")
plt.ylabel("Liczba domów")
plt.title("Rozkład błędów predykcji")
plt.tight_layout()
plt.show()

# comparison.sort_values("AbsDifference", ascending=False).head(10)

# o ile srednio myli sie model (nie kara za duze bledy przez co jest odporny na duze outliery)
print("MAE:", comparison["AbsDifference"].mean())

# o ile srednio myli sie model wzgledem ceny domu
print("Średni błąd %:", comparison["PctDifference"].abs().mean())

# macierz bledu dla cech!
errors = y_train - train_pred

df_err = train_full[top_features].copy()
df_err["Error"] = errors

corr_err = df_err.corr()

import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 10))
sns.heatmap(
    corr_err[["Error"]],
    cmap="coolwarm",
    center=0
)
plt.title("Zależność cech od błędu modelu")
plt.show()


