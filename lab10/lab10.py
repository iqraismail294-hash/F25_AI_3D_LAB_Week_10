import pandas as pd
import matplotlib.pyplot as plt
a=pd.read_csv("insurance.csv")
t="charges"
print("shape:",a.shape)
print("columns:",list(a.columns))
print("Info:",a.info())
print("describe:")
print(a.describe().round(2).to_string())
print("missing:",a.isnull().sum())
print("duplicate:",a.duplicated().sum())
for c in ['smoker','sex','region']:
    print(a[c].value_counts())
    print()
plt.figure(figsize=(12,4))
plt.subplot(1,3,1)
plt.hist(a[t],bins=30)
plt.title("Charges")
plt.subplot(1,3,2)
plt.boxplot(a["bmi"])
plt.title("BMI")
plt.subplot(1,3,3)
avrg=a.groupby("smoker")[t].mean()
plt.bar(avrg.index,avrg.values)
plt.title("smoker")
plt.tight_layout()
plt.savefig("lab10.png",dpi=150)
safe=a.copy()                       
before=len(safe)
safe=safe.drop_duplicates()
for c in safe.columns:
    if safe[c].isnull().any():
        if pd.api.types.is_numeric_dtype(safe[c]):
            safe[c]=safe[c].fillna(safe[c].median())
        else:
            safe[c]=safe[c].fillna(safe[c].mode()[0])
safe["sex"]=safe["sex"].map({"male":1,"female":0})
safe["smoker"]=safe["smoker"].map({"yes":1,"no":0})
safe=pd.get_dummies(safe,columns=["region"],dtype=int)
print("before:",before)
print("after:",len(safe))
print("cleaned:",safe.isnull().sum().sum())
print(safe.head().to_string())
y=safe[t]
X=safe.drop(columns=t)                                 
print('target shape:',y.shape,'featuresshape:',X.shape)
safe.to_csv("insurance_cleaned.csv",index=False)
