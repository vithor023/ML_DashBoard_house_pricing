# %%
from sklearn.linear_model import Ridge
from sklearn.linear_model import Lasso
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


# %%
var_to_replace = {
    'No':0,
    'Yes':1
}
data = preprocessind_data(df, var_to_replace)

# %%
data.info()
# %%
cat_features = data.select_dtypes(include='object').columns
num_features = data.select_dtypes(exclude='object').columns

data_trans = preprocessing_data(data,cat_features,num_features,2)
type(data_trans)