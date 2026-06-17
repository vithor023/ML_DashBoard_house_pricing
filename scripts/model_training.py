# %%
from sklearn.metrics import root_mean_squared_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from sklearn.linear_model import RidgeCV
from sklearn.linear_model import LassoCV
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np

df = pd.read_csv('../data/houses_price.csv')

def dummie_and_dropna(dataframe: pd.DataFrame, var_to_replace : dict) -> pd.DataFrame:
    dataframe.dropna(inplace=True, axis=0)
    dataframe.replace(var_to_replace,inplace=True)

    return dataframe

def preprocessing_data(dataframe: pd.DataFrame,cat_features: list, num_features: list, degree_for_polynominal_regression: int) -> np.ndarray:
    pipe_num = Pipeline(steps=[
        ('standard',StandardScaler()),
        ('polynominal',PolynomialFeatures(degree=degree_for_polynominal_regression,include_bias=False))
    ])

    pipe_cat = Pipeline(steps=[
        ('onehot',OneHotEncoder(sparse_output=False))
    ])

    transformer = ColumnTransformer(transformers=[
        ('pipe_num' ,pipe_num ,num_features),
        ('pipe_cat' , pipe_cat ,cat_features)
    ])

    dataFrame_trans = transformer.fit_transform(dataframe)

    return dataFrame_trans

def ridge_model_training(X_train,y_train,number_vars=100):
    l2_vars = np.logspace(0,3,num=number_vars)

    ridge_cv = RidgeCV(alphas=l2_vars,cv=5)
    ridge_cv.fit(X_train,y_train)

    return ridge_cv

def lasso_model_training(X_train,y_train,number_vars=100):
    l2_vars = np.logspace(0,3,num=number_vars)

    lasso_cv = LassoCV(alphas=l2_vars,cv=5)
    lasso_cv.fit(X_train,y_train)
    lasso_cv

    return lasso_cv

def evaluate_model(X_test, y_test, model,model_name):

    y_pred = model.predict(X_test)
    r2 = r2_score(y_test,y_pred)
    mse = mean_squared_error(y_test,y_pred)
    rmse = root_mean_squared_error(y_test,y_pred)

    metrics = {
        'model_name':model_name,
        'alpha_selected': model.alpha_, 
        'r2_score': r2,
        'mean_squared_error':mse,
        'root_mean_squared_error':rmse
    }

    return metrics

# %%
var_to_replace = {
    'No':0,
    'Yes':1
}
data = dummie_and_dropna(df, var_to_replace)

# %%
data.info()
# %%
y = data['Price']
X = data.drop('Price',axis=1)
cat_features = X.select_dtypes(include='object').columns
num_features = X.select_dtypes(exclude='object').columns


# %%
X_transformed = preprocessing_data(X,cat_features,num_features,2)
X_transformed
X_train, X_test, y_train, y_teste = train_test_split(X_transformed,y,test_size=0.3,random_state=42)

model_lasso = lasso_model_training_evaluante(X_transformed,y)

# %%
model_ridge = ridge_model_training(X_transformed,y)
# %%

evaluate_model(X_test,y_teste,model_lasso,'lasso')
# %%
