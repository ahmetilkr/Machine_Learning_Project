# Gerekli Kütüphane ve Fonksiyonlar
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib
matplotlib.use('Qt5Agg')
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.model_selection import cross_validate, GridSearchCV
import warnings
warnings.simplefilter(action="ignore")
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_rows', 20)
from pandas.api.types import is_numeric_dtype
import shap
from sklearn.neural_network import MLPClassifier

def load_df():
    dff = pd.read_excel(r"C:\Users\ahmet\Desktop\ML_Ders\E Commerce Dataset.xlsx", sheet_name="E Comm")
    return dff

df = load_df()

def check_df(dataframe, head=5):
    print("##################### Shape #####################")
    print(dataframe.shape)
    print("##################### Types #####################")
    print(dataframe.dtypes)
    print("##################### Head #####################")
    print(dataframe.head(head))
    print("##################### Tail #####################")
    print(dataframe.tail(head))
    print("##################### NA #####################")
    print(dataframe.isnull().sum())
    print("##################### Quantiles #####################")
    print(dataframe.quantile([0, 0.05, 0.50, 0.95, 0.99, 1], numeric_only=True).T)


check_df(df)

df = df.drop("CustomerID", axis=1)

# Aynı anlama gelen kategorilerin birleştirilmesi
# Satır bazlı bir düzeltmedir (veriden parametre öğrenmez), bu yüzden ayrımdan önce yapılması sızıntı yaratmaz.
# EDA'dan önce yapılır ki grafiklerde aynı kategori iki ayrı sınıf gibi görünmesin.
df["PreferredLoginDevice"] = df["PreferredLoginDevice"].replace("Phone", "Mobile Phone")
df["PreferredPaymentMode"] = df["PreferredPaymentMode"].replace({"CC": "Credit Card",
                                                                 "COD": "Cash on Delivery"})
df["PreferedOrderCat"] = df["PreferedOrderCat"].replace("Mobile", "Mobile Phone")

def grab_col_names(dataframe, cat_th=10, car_th=20):

    # cat_cols, cat_but_car
    cat_cols = [col for col in dataframe.columns if not is_numeric_dtype(dataframe[col])]
    num_but_cat = [col for col in dataframe.columns if dataframe[col].nunique() < cat_th and is_numeric_dtype(dataframe[col])]
    cat_but_car = [col for col in dataframe.columns if dataframe[col].nunique() > car_th and not is_numeric_dtype(dataframe[col])]
    cat_cols = cat_cols + num_but_cat
    cat_cols = [col for col in cat_cols if col not in cat_but_car]

    # num_cols
    num_cols = [col for col in dataframe.columns if is_numeric_dtype(dataframe[col])]
    num_cols = [col for col in num_cols if col not in num_but_cat]

    # Bu iki değişken az sayıda eşsiz değere sahip olsa da sayısal kabul edilir
    for col in ["HourSpendOnApp", "NumberOfDeviceRegistered"]:
        if col in cat_cols:
            cat_cols.remove(col)
            num_but_cat.remove(col)
            num_cols.append(col)

    print(f"Observations: {dataframe.shape[0]}")
    print(f"Variables: {dataframe.shape[1]}")
    print(f'cat_cols: {len(cat_cols)}')
    print(f'num_cols: {len(num_cols)}')
    print(f'cat_but_car: {len(cat_but_car)}')
    print(f'num_but_cat: {len(num_but_cat)}')

    return cat_cols, num_cols, cat_but_car


cat_cols, num_cols, cat_but_car = grab_col_names(df)






##################################
# KATEGORİK DEĞİŞKENLERİN ANALİZİ
##################################

def cat_summary(dataframe, col_name, plot=False):
    print(pd.DataFrame({col_name: dataframe[col_name].value_counts(),
                        "Ratio": 100 * dataframe[col_name].value_counts() / len(dataframe)}))
    print("##########################################")
    if plot:
        sns.countplot(x=dataframe[col_name], data=dataframe, palette="viridis")
        plt.show(block=True)


for col in cat_cols:
    cat_summary(df, col)



##################################
# NUMERİK DEĞİŞKENLERİN ANALİZİ
##################################


def num_summary(dataframe, numerical_col, plot=False):
    quantiles = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99]
    print(dataframe[numerical_col].describe(quantiles).T)

    if plot:
        dataframe[numerical_col].hist(bins=20)
        plt.xlabel(numerical_col)
        plt.title(numerical_col)
        plt.show(block=True)


for col in num_cols:
    num_summary(df, col, plot=True)

##################################
# NUMERİK DEĞİŞKENLERİN TARGET GÖRE ANALİZİ
##################################


def target_summary_with_num(dataframe, target, numerical_col):
    print(dataframe.groupby(target).agg({numerical_col: "mean"}), end="\n\n\n")


for col in num_cols:
    target_summary_with_num(df, "Churn", col)



##################################
# KORELASYON
##################################

# Korelasyon, olasılık kuramı ve istatistikte iki rassal değişken arasındaki doğrusal ilişkinin yönünü ve gücünü belirtir

corr = df[num_cols + ["Churn"]].corr()

f, ax = plt.subplots(figsize=[18, 13])
sns.heatmap(corr, annot=True, fmt=".2f", ax=ax, cmap="magma")
ax.set_title("Correlation Matrix", fontsize=20)
plt.show(block=True)




#################################
# GÖREV 2: FEATURE ENGINEERING
##################################

##################################
# EKSİK DEĞERLERİN HEDEF İLE İLİŞKİSİ (sadece analiz, veri değişmez)
##################################

def missing_values_table(dataframe, na_name=False):
    na_columns = [col for col in dataframe.columns if dataframe[col].isnull().sum() > 0]
    n_miss = dataframe[na_columns].isnull().sum().sort_values(ascending=False)
    ratio = (dataframe[na_columns].isnull().sum() / dataframe.shape[0] * 100).sort_values(ascending=False)
    missing_df = pd.concat([n_miss, np.round(ratio, 2)], axis=1, keys=['n_miss', 'ratio'])
    print(missing_df, end="\n")
    if na_name:
        return na_columns


def missing_vs_target(dataframe, target, na_columns):
    temp_df = dataframe.copy()
    for col in na_columns:
        temp_df[col + '_NA_FLAG'] = np.where(temp_df[col].isnull(), 1, 0)
    na_flags = temp_df.loc[:, temp_df.columns.str.contains("_NA_")].columns
    for col in na_flags:
        print(pd.DataFrame({"TARGET_MEAN": temp_df.groupby(col)[target].mean(),
                            "Count": temp_df.groupby(col)[target].count()}), end="\n\n\n")


na_columns = missing_values_table(df, na_name=True)
missing_vs_target(df, "Churn", na_columns)


##################################
# 1) TRAIN-TEST AYRIMI (ön işlemeden ÖNCE)
##################################

# Bütün ön işleme parametreleri (medyan, aykırı değer sınırları, log seçimi, encoding, scaler)
# yalnızca train setinden öğrenilir ve test setine aynen uygulanır.
# Aynı ayrım regresyon ve kümeleme bölümlerinde de kullanılacaktır.
df_train, df_test = train_test_split(df, test_size=0.20, random_state=17, stratify=df["Churn"])
df_train = df_train.copy()
df_test = df_test.copy()

df_train.shape, df_test.shape


##################################
# 2) EKSİK DEĞERLERİN DOLDURULMASI (train medyanı ile)
##################################

na_columns = missing_values_table(df_train, na_name=True)

for col in na_columns:
    train_median = df_train[col].median()
    df_train[col] = df_train[col].fillna(train_median)
    df_test[col] = df_test[col].fillna(train_median)

df_train.isnull().sum().sum(), df_test.isnull().sum().sum()


##################################
# 3) AYKIRI DEĞER BASKILAMA (train sınırları ile)
##################################

def outlier_thresholds(dataframe, col_name, q1=0.05, q3=0.95):
    quartile1 = dataframe[col_name].quantile(q1)
    quartile3 = dataframe[col_name].quantile(q3)
    interquantile_range = quartile3 - quartile1
    up_limit = quartile3 + 1.5 * interquantile_range
    low_limit = quartile1 - 1.5 * interquantile_range
    return low_limit, up_limit


def check_outlier(dataframe, col_name, low_limit, up_limit):
    return ((dataframe[col_name] > up_limit) | (dataframe[col_name] < low_limit)).any()


# CashbackAmount regresyonun hedefi olduğu için baskılanmaz
outlier_cols = [col for col in num_cols if col != "CashbackAmount"]

for col in outlier_cols:
    low_limit, up_limit = outlier_thresholds(df_train, col)     # sınırlar sadece train'den
    print(col, check_outlier(df_train, col, low_limit, up_limit))
    df_train[col] = df_train[col].clip(lower=low_limit, upper=up_limit)
    df_test[col] = df_test[col].clip(lower=low_limit, upper=up_limit)


##################################
# 4) ÖZELLİK ÇIKARIMI (FEATURE EXTRACTION)
##################################

# Tüm işlemler satır bazlıdır (veriden parametre öğrenmez), bu yüzden train ve teste ayrı ayrı uygulanır.
# CashbackAmount regresyonun hedefi olduğu için ondan türetilen değişken oluşturulmaz.
def feature_engineering(dataframe):
    dataframe = dataframe.copy()

    # Müşteri kıdemi kategorisi (Tenure: ay cinsinden)
    dataframe["NEW_TENURE_CAT"] = pd.cut(dataframe["Tenure"], bins=[-1, 1, 6, 12, 24, np.inf],
                                         labels=["new", "0_6_month", "6_12_month", "1_2_year", "2_year_plus"]).astype(str)

    # Yeni müşteri mi? (Kıdemi 1 ay veya daha az)
    dataframe["NEW_IS_NEW_CUSTOMER"] = (dataframe["Tenure"] <= 1).astype(int)

    # Son siparişten bu yana geçen gün kategorisi
    dataframe["NEW_RECENCY_CAT"] = pd.cut(dataframe["DaySinceLastOrder"], bins=[-1, 2, 7, 14, np.inf],
                                          labels=["0_2_day", "3_7_day", "8_14_day", "15_day_plus"]).astype(str)

    # Depo-ev uzaklığı kategorisi
    dataframe["NEW_DISTANCE_CAT"] = pd.cut(dataframe["WarehouseToHome"], bins=[0, 10, 20, 30, np.inf],
                                           labels=["near", "middle", "far", "very_far"]).astype(str)

    # Aylık sipariş sıklığı
    dataframe["NEW_ORDER_PER_TENURE"] = dataframe["OrderCount"] / (dataframe["Tenure"] + 1)

    # Şikayet eden ve yeni olan müşteri
    dataframe["NEW_COMPLAIN_NEW_CUSTOMER"] = ((dataframe["Complain"] == 1) & (dataframe["Tenure"] <= 6)).astype(int)

    # Basit risk skoru
    dataframe["NEW_RISK_SCORE"] = ((dataframe["Tenure"] <= 6).astype(int)
                                   + (dataframe["Complain"] == 1).astype(int)
                                   + (dataframe["MaritalStatus"] == "Single").astype(int)
                                   + (dataframe["CityTier"] == 3).astype(int))
    return dataframe


df_train = feature_engineering(df_train)
df_test = feature_engineering(df_test)


##################################
# 5) SINIFLANDIRMA VERİ SETİ
##################################

# Churn hedeftir. CashbackAmount regresyonun hedefi olduğu için sınıflandırmada özellik olarak kullanılmaz.
y_train = df_train["Churn"]
y_test = df_test["Churn"]
X_train = df_train.drop(["Churn", "CashbackAmount"], axis=1)
X_test = df_test.drop(["Churn", "CashbackAmount"], axis=1)

cat_cols, num_cols, cat_but_car = grab_col_names(X_train)


##################################
# 6) ÇARPIKLIK ANALİZİ VE LOG DÖNÜŞÜMÜ (train'e göre karar verilir)
##################################

skewness = X_train[num_cols].skew().sort_values(ascending=False)
print(skewness)

skewed_cols = skewness[abs(skewness) > 1].index.tolist()
print("Çarpık değişkenler:", skewed_cols)

for col in skewed_cols:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    X_train[col].hist(bins=30, ax=axes[0])
    axes[0].set_title(f"{col} (skew: {X_train[col].skew():.2f})")
    np.log1p(X_train[col]).hist(bins=30, ax=axes[1])
    axes[1].set_title(f"log1p({col}) (skew: {np.log1p(X_train[col]).skew():.2f})")
    plt.tight_layout()
    plt.show(block=True)

# Sadece log'un çarpıklığı gerçekten azalttığı değişkenler (train'e göre seçilir)
log_cols = [col for col in skewed_cols if abs(np.log1p(X_train[col]).skew()) < abs(X_train[col].skew())]
print("Log uygulanan değişkenler:", log_cols)

for col in log_cols:
    X_train[col] = np.log1p(X_train[col])
    X_test[col] = np.log1p(X_test[col])


##################################
# 7) ENCODING (train'den öğrenilir)
##################################

# Label Encoding (iki sınıflı metin değişkenleri)
binary_cols = [col for col in X_train.columns if not is_numeric_dtype(X_train[col]) and X_train[col].nunique() == 2]
binary_cols

for col in binary_cols:
    le = LabelEncoder().fit(X_train[col])
    X_train[col] = le.transform(X_train[col])
    X_test[col] = le.transform(X_test[col])

# One-Hot Encoding (2'den fazla sınıflı kategorik değişkenler)
ohe_cols = [col for col in cat_cols if col not in binary_cols and X_train[col].nunique() > 2]
ohe_cols

X_train = pd.get_dummies(X_train, columns=ohe_cols, drop_first=True, dtype=int)
X_test = pd.get_dummies(X_test, columns=ohe_cols, drop_first=True, dtype=int)

# Test setinde train'de olmayan bir sütun oluşursa silinir, eksik sütun varsa 0 ile eklenir
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

X_train.shape, X_test.shape


##################################
# 8) STANDARTLAŞTIRMA (train'den öğrenilir)
##################################

scaler = StandardScaler()
X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test[num_cols] = scaler.transform(X_test[num_cols])


##################################
# 9) BASE MODELLER (sadece train üzerinde CV)
##################################

def base_models(X, y, scoring=["roc_auc", "f1", "accuracy", "precision", "recall"]):
    models = [("LR", LogisticRegression(max_iter=1000)),
              ("KNN", KNeighborsClassifier()),
              ("SVC", SVC(random_state=17)),
              ("CART", DecisionTreeClassifier(random_state=17)),
              ("RF", RandomForestClassifier(random_state=17)),
              ("Adaboost", AdaBoostClassifier(random_state=17)),
              ("GBM", GradientBoostingClassifier(random_state=17)),
              ("XGBoost", XGBClassifier(random_state=17)),
              ("ANN", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, early_stopping=True, random_state=17))
              ]
    results = []
    for name, model in models:
        cv = cross_validate(model, X, y, cv=5, scoring=scoring, n_jobs=-1)
        results.append({"Model": name,
                        "ROC_AUC": round(cv["test_roc_auc"].mean(), 4),
                        "F1": round(cv["test_f1"].mean(), 4),
                        "Accuracy": round(cv["test_accuracy"].mean(), 4),
                        "Precision": round(cv["test_precision"].mean(), 4),
                        "Recall": round(cv["test_recall"].mean(), 4)})
    results_df = pd.DataFrame(results).sort_values("F1", ascending=False)
    print(results_df)
    return results_df


base_models(X_train, y_train)


##################################
# 10) HİPERPARAMETRE OPTİMİZASYONU (RF ve XGBoost, sadece train üzerinde)
##################################

rf_params = {"max_depth": [10, 20, None],
             "max_features": [5, 7, "sqrt"],
             "min_samples_split": [2, 5, 10],
             "min_samples_leaf": [1, 2],
             "n_estimators": [300, 500],
             "class_weight": [None, "balanced"]}

xgboost_params = {"learning_rate": [0.01, 0.05, 0.1],
                  "max_depth": [4, 6, 8],
                  "n_estimators": [300, 500, 1000],
                  "colsample_bytree": [0.7, 1],
                  "subsample": [0.8, 1],
                  "scale_pos_weight": [1, 5]}

classifiers = [("RF", RandomForestClassifier(random_state=17), rf_params),
               ("XGBoost", XGBClassifier(eval_metric="logloss", random_state=17), xgboost_params)]


def hyperparameter_optimization(X, y, cv=5, scoring="f1"):
    best_models = {}
    for name, classifier, params in classifiers:
        print(f"########## {name} ##########")
        cv_before = cross_validate(classifier, X, y, cv=cv, scoring=scoring, n_jobs=-1)["test_score"].mean()
        print(f"{scoring} (Before): {round(cv_before, 4)}")

        gs_best = GridSearchCV(classifier, params, cv=cv, scoring=scoring, n_jobs=-1, verbose=1).fit(X, y)
        print(f"{scoring} (After): {round(gs_best.best_score_, 4)}")
        print(f"{name} best params: {gs_best.best_params_}", end="\n\n")

        best_models[name] = classifier.set_params(**gs_best.best_params_)
    return best_models


best_models = hyperparameter_optimization(X_train, y_train)

##################################
# 10b) ANN MİMARİ VE HİPERPARAMETRE DENEMESİ (sadece train üzerinde CV)
##################################

# hidden_layer_sizes: gizli katman sayısı ve her katmandaki nöron sayısı
# alpha: L2 düzenlileştirme katsayısı (büyüdükçe aşırı uyuma karşı koruma artar)
# early_stopping: train'in %10'u doğrulama için ayrılır, doğrulama skoru iyileşmeyince eğitim durur

ann_archs = [(16,), (64,), (64, 32), (128, 64), (128, 64, 32)]
ann_results = []

for h in ann_archs:
    for alpha in [0.0001, 0.01]:
        ann = MLPClassifier(hidden_layer_sizes=h, alpha=alpha, max_iter=1000,
                            early_stopping=True, random_state=17)
        cv = cross_validate(ann, X_train, y_train, cv=5, scoring="f1", return_train_score=True, n_jobs=-1)
        ann_results.append({"Mimari": str(h),
                            "alpha": alpha,
                            "Train_F1": round(cv["train_score"].mean(), 4),
                            "CV_F1": round(cv["test_score"].mean(), 4),
                            "Fark": round(cv["train_score"].mean() - cv["test_score"].mean(), 4)})

ann_df = pd.DataFrame(ann_results).sort_values("CV_F1", ascending=False)
print(ann_df)

# CV F1'e göre en iyi ANN
best_ann = ann_df.iloc[0]
ann_tuned = MLPClassifier(hidden_layer_sizes=eval(best_ann["Mimari"]), alpha=best_ann["alpha"],
                          max_iter=1000, early_stopping=True, random_state=17)
print("Seçilen ANN:", best_ann["Mimari"], "alpha =", best_ann["alpha"])

##################################
# 11) EŞİK DEĞERİ (THRESHOLD) SEÇİMİ (sadece train üzerinde CV, test kullanılmaz)
##################################

# Eşik de bir model ayarıdır; bu yüzden final değerlendirmeden ÖNCE, yalnız train CV ile seçilir.
from sklearn.model_selection import cross_val_predict

thresholds = np.arange(0.10, 0.91, 0.05)
min_gain = 0.01          # eşik ancak CV F1'i en az 0.01 artırıyorsa 0.5 yerine kullanılır
chosen_thresholds = {}   # final değerlendirmede kullanılacak eşikler

for name, model in [("ANN_tuned", ann_tuned),
                    ("RF_tuned", best_models["RF"]),
                    ("XGBoost_tuned", best_models["XGBoost"])]:

    # Train üzerinde CV ile olasılık tahminleri (her gözlem, onu görmemiş bir modelden tahmin edilir)
    train_probs = cross_val_predict(model, X_train, y_train, cv=5, method="predict_proba")[:, 1]

    # Farklı eşiklerde F1, Precision, Recall
    th_results = []
    for th in thresholds:
        preds = (train_probs >= th).astype(int)
        th_results.append({"Threshold": round(th, 2),
                           "F1": round(f1_score(y_train, preds), 4),
                           "Precision": round(precision_score(y_train, preds, zero_division=0), 4),
                           "Recall": round(recall_score(y_train, preds), 4)})

    th_df = pd.DataFrame(th_results)
    best_th = th_df.loc[th_df["F1"].idxmax(), "Threshold"]
    best_f1 = th_df["F1"].max()
    f1_at_05 = f1_score(y_train, (train_probs >= 0.5).astype(int))

    # Karar: kazanç küçükse varsayılan 0.5 korunur
    chosen_thresholds[name] = best_th if best_f1 - f1_at_05 >= min_gain else 0.5

    print(f"########## {name} ##########")
    print(th_df)
    print(f"CV F1 (0.5): {f1_at_05:.4f} | En iyi eşik: {best_th} (CV F1: {best_f1:.4f})")
    print(f"Seçilen eşik: {chosen_thresholds[name]}", end="\n\n")

    # Eşik grafiği
    plt.figure(figsize=(10, 6))
    plt.plot(th_df["Threshold"], th_df["F1"], label="F1", marker="o")
    plt.plot(th_df["Threshold"], th_df["Precision"], label="Precision", marker="o")
    plt.plot(th_df["Threshold"], th_df["Recall"], label="Recall", marker="o")
    plt.axvline(chosen_thresholds[name], color="gray", linestyle="--", label=f"Seçilen eşik: {chosen_thresholds[name]}")
    plt.xlabel("Eşik Değeri")
    plt.ylabel("Skor")
    plt.title(f"{name} - Eşik Değerine Göre Metrikler (Train CV)")
    plt.legend()
    plt.show(block=True)


##################################
# 12) FİNAL DEĞERLENDİRME: BASELINE DAHİL CV / EĞİTİM / TEST TABLOSU (test burada ilk kez kullanılır)
##################################

from sklearn.dummy import DummyClassifier

# Baseline: hiçbir değişkene bakmadan herkese en sık sınıfı ("churn değil") tahmin eder
final_models = {"Baseline": DummyClassifier(strategy="most_frequent"),
                "ANN_tuned": ann_tuned,
                "RF_tuned": best_models["RF"],
                "XGBoost_tuned": best_models["XGBoost"]}

# Eşik seçilmeyen modeller varsayılan 0.5 eşiğini kullanır
final_thresholds = {name: chosen_thresholds.get(name, 0.5) for name in final_models}


def predict_with_threshold(model, X, th):
    return (model.predict_proba(X)[:, 1] >= th).astype(int)


summary = []
for name, model in final_models.items():
    th = final_thresholds[name]

    # CV: sadece train üzerinde 5 katlı çapraz doğrulama (seçilen eşikle)
    cv_probs = cross_val_predict(model, X_train, y_train, cv=5, method="predict_proba")[:, 1]
    cv_f1 = f1_score(y_train, (cv_probs >= th).astype(int))

    # Train'in tamamıyla eğit
    model.fit(X_train, y_train)

    # Eğitim skoru: modelin eğitildiği veride başarısı (aşırı uyumu görmek için)
    train_pred = predict_with_threshold(model, X_train, th)

    # Test skoru: modelin hiç görmediği veride başarısı
    y_pred = predict_with_threshold(model, X_test, th)

    summary.append({"Model": name,
                    "Eşik": th,
                    "CV_F1": round(cv_f1, 4),
                    "Train_F1": round(f1_score(y_train, train_pred), 4),
                    "Test_F1": round(f1_score(y_test, y_pred), 4),
                    "Test_Accuracy": round(accuracy_score(y_test, y_pred), 4),
                    "Test_Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
                    "Test_Recall": round(recall_score(y_test, y_pred), 4)})

summary_df = pd.DataFrame(summary)
print(summary_df)


##################################
# 13) CONFUSION MATRIX (test seti, tüm modeller, seçilen eşiklerle)
##################################

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

for ax, (name, model) in zip(axes.flatten(), final_models.items()):
    y_pred = predict_with_threshold(model, X_test, final_thresholds[name])
    cm = confusion_matrix(y_test, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=["Churn Değil", "Churn"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{name} (eşik: {final_thresholds[name]})\nF1: {f1_score(y_test, y_pred):.4f}")

plt.tight_layout()
plt.show(block=True)


##################################
# 14) SHAP ANALİZİ (RF_tuned ve XGBoost_tuned)
##################################


for name in ["RF_tuned", "XGBoost_tuned"]:
    model = final_models[name]

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test, check_additivity=False)

    # RF iki sınıf için ayrı değer döndürür; churn (1) sınıfını alıyoruz
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    elif shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    # 1) Ortalama etki
    shap.summary_plot(shap_values, X_test, plot_type="bar", max_display=20, show=False)
    plt.title(f"{name} - SHAP Ortalama Etki")
    plt.tight_layout()
    plt.show(block=True)

    # 2) Etkinin yönü
    shap.summary_plot(shap_values, X_test, max_display=20, show=False)
    plt.title(f"{name} - SHAP Etki Yönü")
    plt.tight_layout()
    plt.show(block=True)


#####################################################################
#####################################################################
# GÖREV 3: REGRESYON (hedef: CashbackAmount)
#####################################################################
#####################################################################

# Sınıflandırmadaki 1-4. adımlar (train-test ayrımı, eksik değer, aykırı değer, özellik çıkarımı)
# hedeften bağımsızdır; aynı df_train / df_test burada da kullanılır ("aynı bölme" ilkesi).
# Sonraki adımlar (log, encoding, scaler) regresyonun X'i farklı olduğu için yeniden, yalnız train'den öğrenilir.

from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.dummy import DummyRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


##################################
# R5) REGRESYON VERİ SETİ
##################################

# y: CashbackAmount (sürekli tutar). X'ten çıkarılanlar:
# - Churn: sınıflandırmanın hedefi, diğer görevlerde özellik olarak kullanılamaz
# - NEW_RISK_SCORE, NEW_COMPLAIN_NEW_CUSTOMER: churn oranlarına bakılarak tasarlandıkları için çıkarılır
reg_drop = ["CashbackAmount", "Churn", "NEW_RISK_SCORE", "NEW_COMPLAIN_NEW_CUSTOMER"]

y_train_reg = df_train["CashbackAmount"]
y_test_reg = df_test["CashbackAmount"]
X_train_reg = df_train.drop(reg_drop, axis=1)
X_test_reg = df_test.drop(reg_drop, axis=1)

cat_cols_reg, num_cols_reg, cat_but_car_reg = grab_col_names(X_train_reg)

# Hedefin dağılımı
y_train_reg.describe()
y_train_reg.hist(bins=30)
plt.title("CashbackAmount Dağılımı (train)")
plt.show(block=True)


##################################
# R6) ÇARPIKLIK ANALİZİ VE LOG DÖNÜŞÜMÜ (train'e göre karar verilir)
##################################

skewness_reg = X_train_reg[num_cols_reg].skew().sort_values(ascending=False)
print(skewness_reg)

skewed_cols_reg = skewness_reg[abs(skewness_reg) > 1].index.tolist()
print("Çarpık değişkenler:", skewed_cols_reg)

for col in skewed_cols_reg:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    X_train_reg[col].hist(bins=30, ax=axes[0])
    axes[0].set_title(f"{col} (skew: {X_train_reg[col].skew():.2f})")
    np.log1p(X_train_reg[col]).hist(bins=30, ax=axes[1])
    axes[1].set_title(f"log1p({col}) (skew: {np.log1p(X_train_reg[col]).skew():.2f})")
    plt.tight_layout()
    plt.show(block=True)

log_cols_reg = [col for col in skewed_cols_reg
                if abs(np.log1p(X_train_reg[col]).skew()) < abs(X_train_reg[col].skew())]
print("Log uygulanan değişkenler:", log_cols_reg)

for col in log_cols_reg:
    X_train_reg[col] = np.log1p(X_train_reg[col])
    X_test_reg[col] = np.log1p(X_test_reg[col])


##################################
# R7) ENCODING (train'den öğrenilir)
##################################

binary_cols_reg = [col for col in X_train_reg.columns
                   if not is_numeric_dtype(X_train_reg[col]) and X_train_reg[col].nunique() == 2]

for col in binary_cols_reg:
    le = LabelEncoder().fit(X_train_reg[col])
    X_train_reg[col] = le.transform(X_train_reg[col])
    X_test_reg[col] = le.transform(X_test_reg[col])

ohe_cols_reg = [col for col in cat_cols_reg if col not in binary_cols_reg and X_train_reg[col].nunique() > 2]

X_train_reg = pd.get_dummies(X_train_reg, columns=ohe_cols_reg, drop_first=True, dtype=int)
X_test_reg = pd.get_dummies(X_test_reg, columns=ohe_cols_reg, drop_first=True, dtype=int)
X_test_reg = X_test_reg.reindex(columns=X_train_reg.columns, fill_value=0)

X_train_reg.shape, X_test_reg.shape


##################################
# R8) STANDARTLAŞTIRMA (train'den öğrenilir)
##################################

scaler_reg = StandardScaler()
X_train_reg[num_cols_reg] = scaler_reg.fit_transform(X_train_reg[num_cols_reg])
X_test_reg[num_cols_reg] = scaler_reg.transform(X_test_reg[num_cols_reg])


##################################
# R9) BASE MODELLER (sadece train üzerinde CV)
##################################

# Birincil ölçüt: RMSE (birimi hedefle aynı, TL). sklearn hata ölçütlerini negatif döndürdüğü için başına - konur.
def base_models_reg(X, y, scoring=["neg_root_mean_squared_error", "neg_mean_squared_error",
                                   "neg_mean_absolute_error", "r2"]):
    models = [("LR", LinearRegression()),
              ("KNN", KNeighborsRegressor()),
              ("SVR", SVR()),
              ("CART", DecisionTreeRegressor(random_state=17)),
              ("RF", RandomForestRegressor(random_state=17)),
              ("Adaboost", AdaBoostRegressor(random_state=17)),
              ("GBM", GradientBoostingRegressor(random_state=17)),
              ("XGBoost", XGBRegressor(random_state=17)),
              ("ANN", MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=1000, early_stopping=True, random_state=17))
              ]
    results = []
    for name, model in models:
        cv = cross_validate(model, X, y, cv=5, scoring=scoring, n_jobs=-1)
        results.append({"Model": name,
                        "RMSE": round(-cv["test_neg_root_mean_squared_error"].mean(), 4),
                        "MSE": round(-cv["test_neg_mean_squared_error"].mean(), 4),
                        "MAE": round(-cv["test_neg_mean_absolute_error"].mean(), 4),
                        "R2": round(cv["test_r2"].mean(), 4)})
    results_df = pd.DataFrame(results).sort_values("RMSE", ascending=True)
    print(results_df)
    return results_df


base_models_reg(X_train_reg, y_train_reg)


##################################
# R10) HİPERPARAMETRE OPTİMİZASYONU (RF ve XGBoost, sadece train üzerinde)
##################################

rf_params_reg = {"max_depth": [10, 20, None],
                 "max_features": [0.5, 0.7, 1.0],
                 "min_samples_split": [2, 5, 10],
                 "min_samples_leaf": [1, 3, 5],
                 "n_estimators": [500]}

xgboost_params_reg = {"learning_rate": [0.03, 0.05, 0.1],
                      "max_depth": [3, 4, 6],
                      "n_estimators": [500, 1000],
                      "colsample_bytree": [0.7, 1],
                      "subsample": [0.7, 0.8],
                      "min_child_weight": [1, 5],
                      "reg_lambda": [1, 10]}

regressors = [("RF", RandomForestRegressor(random_state=17), rf_params_reg),
              ("XGBoost", XGBRegressor(random_state=17), xgboost_params_reg)]


def hyperparameter_optimization_reg(X, y, cv=5, scoring="neg_root_mean_squared_error"):
    best_models = {}
    for name, regressor, params in regressors:
        print(f"########## {name} ##########")
        cv_before = -cross_validate(regressor, X, y, cv=cv, scoring=scoring, n_jobs=-1)["test_score"].mean()
        print(f"RMSE (Before): {round(cv_before, 4)}")

        gs_best = GridSearchCV(regressor, params, cv=cv, scoring=scoring, n_jobs=-1, verbose=1).fit(X, y)
        print(f"RMSE (After): {round(-gs_best.best_score_, 4)}")
        print(f"{name} best params: {gs_best.best_params_}", end="\n\n")

        best_models[name] = regressor.set_params(**gs_best.best_params_)
    return best_models


best_models_reg = hyperparameter_optimization_reg(X_train_reg, y_train_reg)


##################################
# R10b) ANN MİMARİ VE HİPERPARAMETRE DENEMESİ (sadece train üzerinde CV)
##################################

ann_archs_reg = [(16,), (64,), (64, 32), (128, 64), (128, 64, 32)]
ann_results_reg = []

for h in ann_archs_reg:
    for alpha in [0.0001, 0.01]:
        ann = MLPRegressor(hidden_layer_sizes=h, alpha=alpha, max_iter=1000,
                           early_stopping=True, random_state=17)
        cv = cross_validate(ann, X_train_reg, y_train_reg, cv=5, scoring="neg_root_mean_squared_error",
                            return_train_score=True, n_jobs=-1)
        ann_results_reg.append({"Mimari": str(h),
                                "alpha": alpha,
                                "Train_RMSE": round(-cv["train_score"].mean(), 4),
                                "CV_RMSE": round(-cv["test_score"].mean(), 4),
                                "Fark": round(-cv["test_score"].mean() + cv["train_score"].mean(), 4)})

ann_df_reg = pd.DataFrame(ann_results_reg).sort_values("CV_RMSE", ascending=True)
print(ann_df_reg)

# CV RMSE'ye göre en iyi ANN (RMSE'de düşük daha iyidir)
best_ann_reg = ann_df_reg.iloc[0]
ann_tuned_reg = MLPRegressor(hidden_layer_sizes=eval(best_ann_reg["Mimari"]), alpha=best_ann_reg["alpha"],
                             max_iter=1000, early_stopping=True, random_state=17)
print("Seçilen ANN:", best_ann_reg["Mimari"], "alpha =", best_ann_reg["alpha"])


##################################
# R11) FİNAL DEĞERLENDİRME: BASELINE DAHİL CV / EĞİTİM / TEST TABLOSU (test burada ilk kez kullanılır)
##################################

# Baseline: hiçbir değişkene bakmadan herkese train setindeki ortalama cashback'i tahmin eder
final_models_reg = {"Baseline": DummyRegressor(strategy="mean"),
                    "ANN_tuned": ann_tuned_reg,
                    "RF_tuned": best_models_reg["RF"],
                    "XGBoost_tuned": best_models_reg["XGBoost"]}


def reg_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {"MAE": mean_absolute_error(y_true, y_pred),
            "MSE": mse,
            "RMSE": np.sqrt(mse),
            "R2": r2_score(y_true, y_pred)}


summary_reg = []
for name, model in final_models_reg.items():
    # CV: sadece train üzerinde 5 katlı çapraz doğrulama (birincil ölçüt RMSE)
    cv_rmse = -cross_validate(model, X_train_reg, y_train_reg, cv=5,
                              scoring="neg_root_mean_squared_error", n_jobs=-1)["test_score"].mean()

    # Train'in tamamıyla eğit
    model.fit(X_train_reg, y_train_reg)

    train_m = reg_metrics(y_train_reg, model.predict(X_train_reg))   # eğitim başarımı
    test_m = reg_metrics(y_test_reg, model.predict(X_test_reg))      # test başarımı

    # Ödevdeki tablo biçimi: her hücrede "eğitim / test"
    summary_reg.append({"Model": name,
                        "CV_RMSE": round(cv_rmse, 2),
                        "MAE (eğitim / test)": f"{train_m['MAE']:.2f} / {test_m['MAE']:.2f}",
                        "MSE (eğitim / test)": f"{train_m['MSE']:.2f} / {test_m['MSE']:.2f}",
                        "RMSE (eğitim / test)": f"{train_m['RMSE']:.2f} / {test_m['RMSE']:.2f}",
                        "R2 (eğitim / test)": f"{train_m['R2']:.4f} / {test_m['R2']:.4f}"})

# MAPE eklenmedi: CashbackAmount'ta sıfıra yakın değerler olduğu için MAPE çok büyük / tanımsız çıkar
print("Sıfıra yakın (< 10) hedef değeri sayısı (train):", (y_train_reg < 10).sum())

summary_reg_df = pd.DataFrame(summary_reg)
print(summary_reg_df)


##################################
# R12) GERÇEK - TAHMİN GRAFİĞİ (test seti, tüm modeller)
##################################

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
lims = [y_test_reg.min() - 10, y_test_reg.max() + 10]

for ax, (name, model) in zip(axes.flatten(), final_models_reg.items()):
    y_pred_reg = model.predict(X_test_reg)
    ax.scatter(y_test_reg, y_pred_reg, alpha=0.4, s=12)
    ax.plot(lims, lims, color="red", linestyle="--", label="Mükemmel tahmin (y = x)")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Gerçek CashbackAmount")
    ax.set_ylabel("Tahmin")
    ax.set_title(f"{name}\nTest RMSE: {np.sqrt(mean_squared_error(y_test_reg, y_pred_reg)):.2f} | "
                 f"R2: {r2_score(y_test_reg, y_pred_reg):.4f}")
    ax.legend(loc="upper left")

plt.tight_layout()
plt.show(block=True)


##################################
# R13) SHAP ANALİZİ (RF_tuned ve XGBoost_tuned)
##################################

# Regresyonda SHAP değeri, değişkenin tahmini kaç TL yukarı/aşağı ittiğini gösterir.
for name in ["RF_tuned", "XGBoost_tuned"]:
    model = final_models_reg[name]

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test_reg, check_additivity=False)

    # 1) Ortalama etki
    shap.summary_plot(shap_values, X_test_reg, plot_type="bar", max_display=20, show=False)
    plt.title(f"{name} - SHAP Ortalama Etki (Regresyon)")
    plt.tight_layout()
    plt.show(block=True)

    # 2) Etkinin yönü
    shap.summary_plot(shap_values, X_test_reg, max_display=20, show=False)
    plt.title(f"{name} - SHAP Etki Yönü (Regresyon)")
    plt.tight_layout()
    plt.show(block=True)


#####################################################################
#####################################################################
# GÖREV 4: KÜMELEME (gözetimsiz öğrenme)
#####################################################################
#####################################################################

# Kümelemede hedef değişken yoktur; model "doğru cevabı" bilmeden yalnızca özelliklerin benzerliğine göre
# doğal gruplar arar. Bu yüzden baseline / CV / test değerlendirmesi yapılmaz.
# Aynı df_train kullanılır: eksik değerler ve aykırı değerler zaten train'den öğrenilen değerlerle işlendi.

from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, adjusted_rand_score
from scipy.cluster.hierarchy import linkage, dendrogram


##################################
# K1) KÜMELEME VERİ SETİ
##################################

# Diğer görevlerin hedefleri (Churn, CashbackAmount) ve churn'e göre tasarlanan değişkenler kullanılmaz.
# K-Means uzaklık temelli olduğu için yalnız sayısal / sıralı değişkenler seçilir;
# 0/1 dummy değişkenler uzaklık hesabını bozacağından kümelemeye alınmaz.
clu_cols = ["Tenure", "WarehouseToHome", "HourSpendOnApp", "NumberOfDeviceRegistered", "NumberOfAddress",
            "OrderAmountHikeFromlastYear", "CouponUsed", "OrderCount", "DaySinceLastOrder", "SatisfactionScore"]

X_clu = df_train[clu_cols].copy()


##################################
# K2) LOG DÖNÜŞÜMÜ VE ÖLÇEKLEME (train'den öğrenilir)
##################################

# Çarpık değişkenler uzaklık hesabında uç değerlerin baskın olmasına yol açar; aynı kuralla log uygulanır.
skewness_clu = X_clu.skew()
log_cols_clu = [col for col in clu_cols
                if abs(skewness_clu[col]) > 1 and abs(np.log1p(X_clu[col]).skew()) < abs(skewness_clu[col])]
print("Log uygulanan değişkenler:", log_cols_clu)

for col in log_cols_clu:
    X_clu[col] = np.log1p(X_clu[col])

# Ölçekleme şarttır: K-Means Öklid uzaklığı kullanır. Ölçeklenmezse büyük aralıklı değişkenler
# (ör. Tenure 0-30) küçük aralıklılara (ör. SatisfactionScore 1-5) göre uzaklığı domine eder.
scaler_clu = StandardScaler()
X_clu_scaled = scaler_clu.fit_transform(X_clu)


##################################
# K3) KÜME SAYISININ SEÇİMİ: DİRSEK YÖNTEMİ VE SILHOUETTE
##################################

k_range = range(2, 11)
inertias = []
silhouettes = []

for k in k_range:
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=17).fit(X_clu_scaled)
    inertias.append(kmeans.inertia_)                                          # küme içi kareler toplamı
    silhouettes.append(silhouette_score(X_clu_scaled, kmeans.labels_))

elbow_df = pd.DataFrame({"k": list(k_range),
                         "Inertia": np.round(inertias, 0),
                         "Inertia_Azalış": np.round(-np.diff([np.nan] + inertias), 0),
                         "Silhouette": np.round(silhouettes, 4)})
print(elbow_df)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(list(k_range), inertias, marker="o")
axes[0].set_xlabel("Küme sayısı (k)")
axes[0].set_ylabel("Inertia (küme içi kareler toplamı)")
axes[0].set_title("Dirsek Yöntemi")
axes[1].plot(list(k_range), silhouettes, marker="o", color="green")
axes[1].set_xlabel("Küme sayısı (k)")
axes[1].set_ylabel("Silhouette skoru")
axes[1].set_title("Silhouette Skoru")
plt.tight_layout()
plt.show(block=True)

# Dirsek grafiğinde azalış k=4'ten sonra belirgin şekilde yavaşlıyor; k=4 ayrıca alan anlamı en net kümeleri veriyor.
best_k = 3


##################################
# K4) K-MEANS
##################################

kmeans_final = KMeans(n_clusters=best_k, n_init=10, random_state=17).fit(X_clu_scaled)
kmeans_labels = kmeans_final.labels_

print("K-Means silhouette:", round(silhouette_score(X_clu_scaled, kmeans_labels), 4))
print(pd.Series(kmeans_labels).value_counts().sort_index())


##################################
# K5) HİYERARŞİK KÜMELEME (Ward)
##################################

# Dendrogram: kümelerin hangi uzaklıkta birleştiğini gösterir; uzun dikey çizgiler doğal ayrımlara işaret eder.
hc_linkage = linkage(X_clu_scaled, method="ward")

plt.figure(figsize=(12, 6))
dendrogram(hc_linkage, truncate_mode="lastp", p=30, show_contracted=True, leaf_font_size=10)
plt.axhline(y=(hc_linkage[-best_k, 2] + hc_linkage[-best_k + 1, 2]) / 2, color="red", linestyle="--", label=f"{best_k} küme kesimi")
plt.xlabel("Gözlem grupları")
plt.ylabel("Uzaklık")
plt.title("Hiyerarşik Kümeleme Dendrogramı (Ward)")
plt.legend()
plt.show(block=True)

hc_final = AgglomerativeClustering(n_clusters=best_k, linkage="ward").fit(X_clu_scaled)
hc_labels = hc_final.labels_

print("Hiyerarşik silhouette:", round(silhouette_score(X_clu_scaled, hc_labels), 4))
# İki yöntemin kümeleri ne kadar örtüşüyor? (1 = birebir aynı, 0 = rastgele düzeyde)
print("K-Means ile Hiyerarşik uyumu (ARI):", round(adjusted_rand_score(kmeans_labels, hc_labels), 4))


##################################
# K6) KÜMELERİN YORUMLANMASI (alan anlamı)
##################################

# Profiller orijinal (log/ölçek öncesi) değerlerle çıkarılır ki yorumlanabilsin.
# Churn ve CashbackAmount kümelemede KULLANILMADI; yalnız oluşan kümeleri yorumlamak için sonradan bakılır.
profile = df_train[clu_cols + ["Churn", "CashbackAmount"]].copy()
profile["KMeans_Küme"] = kmeans_labels

kmeans_profile = profile.groupby("KMeans_Küme").mean().round(2)
kmeans_profile["Müşteri_Sayısı"] = profile["KMeans_Küme"].value_counts().sort_index()
print(kmeans_profile.T)

# Kategorik değişkenlerin kümelere göre dağılımı (yorum için)
for col in ["PreferredLoginDevice", "MaritalStatus", "PreferedOrderCat"]:
    print(pd.crosstab(profile["KMeans_Küme"], df_train[col], normalize="index").round(2), end="\n\n")

# Küme profillerinin görselleştirilmesi (ölçeklenmiş ortalamalar: 0 = genel ortalama)
centers = pd.DataFrame(kmeans_final.cluster_centers_, columns=clu_cols)
plt.figure(figsize=(12, 5))
sns.heatmap(centers, annot=True, fmt=".2f", cmap="RdBu_r", center=0)
plt.xlabel("Değişken")
plt.ylabel("Küme")
plt.title("K-Means Küme Merkezleri (ölçeklenmiş, 0 = genel ortalama)")
plt.tight_layout()
plt.show(block=True)