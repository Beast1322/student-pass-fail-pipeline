import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
np.random.seed(42); n=200
attendance=np.random.randint(30,100,n); marks=np.random.randint(20,100,n); study_hours=np.random.randint(0,10,n)
score=attendance*0.4+marks*0.5+study_hours*2
result=np.where(score+np.random.randn(n)*10>55,"Pass","Fail")
df=pd.DataFrame({"attendance":attendance,"marks":marks,"study_hours":study_hours,"result":result})
X=df[["attendance","marks","study_hours"]]; y=df["result"]
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
model=Pipeline([("imputer",SimpleImputer(strategy="mean")),("scaler",StandardScaler()),("classifier",LogisticRegression())])
grid=GridSearchCV(model,{"classifier__C":[0.01,0.1,1,10]},cv=5); grid.fit(X_train,y_train)
print("Best C:",grid.best_params_); print("CV score:",grid.best_score_); print("Test score:",accuracy_score(y_test,grid.predict(X_test)))
