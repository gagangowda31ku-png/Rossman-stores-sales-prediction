import pandas as pd
import numpy as np
import os
import warnings

from sklearn.preprocessing import StandardScaler , MinMaxScaler , OneHotEncoder ,PowerTransformer
from sklearn.impute import KNNImputer , SimpleImputer
from sklearn.model_selection import train_test_split , KFold , cross_validate

warnings.filterwarnings('ignore')

def read(merged_path :str , merged_test_path : str) -> pd.DataFrame:
    try:
        merged_df = pd.read_csv(merged_path)
        merged_test_df = pd.read_csv(merged_test_path)
        
        return merged_df , merged_test_df

    except pd.errors.ParserError as e:
        print(f"Failed to pase the given csv file")
        print(e)
        raise
    except pd.errors.EmptyDataError as e:
        print(f"No data in the given file")
        print(e)
        raise

    except pd.errors.DtypeWarning as e:
        print("Mixing data type in the columns")
        print(e)
        raise
    except FileNotFoundError as e:
        print(f"The given csv path does`nt have any data")
        print(e)
        raise 
    except Exception as e:
        print(e)
        raise

def split_date(df: pd.DataFrame)-> pd.DataFrame:
    df['Date'] = pd.to_datetime(df.Date)
    df['Year'] = df.Date.dt.year
    df['Month'] = df.Date.dt.month
    df['Weekday'] = df.Date.dt.weekday
    df['Day'] = df.Date.dt.day
    return df


def get_input_target(merged_df:pd.DataFrame , merged_test_df: pd.DataFrame):

    input_cols = ['DayOfWeek','Open','Promo', 'Promo2',
    'Promo2SinceWeek' ,  'Promo2SinceYear','StateHoliday', 
    'SchoolHoliday','StoreType','Year','Month','comp_month',
    'CompetitionDistance','Assortment' , 'Day']

    target_col = 'Sales'

    train_input = merged_df[input_cols]
    train_target = merged_df[target_col]

    test_input = merged_test_df[input_cols]
    


    numeric_cols = train_input.select_dtypes(include = np.number).columns.tolist()
    categorical_cols = train_input.select_dtypes(include = 'object').columns.tolist()
    return train_input  , test_input , train_target  , numeric_cols , categorical_cols

def comp_month(df):
    df['comp_month'] = 12*(df["Year"] - df["CompetitionOpenSinceYear"]) + df["Month"] - df["CompetitionOpenSinceMonth"]
    df['comp_month'] = df.comp_month.map(lambda x: 0 if x < 0 else x).fillna(0)
    return df

def fill_comp_distance(train_input , test_input):
    max_distance = train_input.CompetitionDistance.max()
    train_input.CompetitionDistance.fillna(max_distance ** 2,inplace  =True)
    test_input.CompetitionDistance.fillna(max_distance ** 2,inplace = True)
    return train_input , test_input


def impute_standardize(train_input:pd.DataFrame  , test_input:pd.DataFrame , numeric_cols)-> pd.DataFrame:
    imputer = KNNImputer(n_neighbors  = 5 ,weights = 'distance').fit(train_input[numeric_cols])

    train_input[numeric_cols] = imputer.transform(train_input[numeric_cols])
    test_input[numeric_cols] = imputer.transform(test_input[numeric_cols])
    
    scaler = PowerTransformer(method = 'yeo-johnson' , standardize = True).fit(train_input[numeric_cols])

    train_input[numeric_cols] = scaler.transform(train_input[numeric_cols])
    test_input[numeric_cols] = scaler.transform(test_input[numeric_cols])

    return train_input  , test_input

def categorical_preprocess(train_input:pd.DataFrame , test_input:pd.DataFrame , categorical_cols)->pd.DataFrame:
    imputer_c = SimpleImputer(strategy= 'most_frequent').fit(train_input[categorical_cols])
    
    train_input[categorical_cols] = imputer_c.transform(train_input[categorical_cols])
    test_input[categorical_cols] = imputer_c.transform(test_input[categorical_cols])

    encoder = OneHotEncoder(sparse_output = False , handle_unknown = 'ignore').fit(train_input[categorical_cols])
    encoded_col = encoder.get_feature_names_out(categorical_cols)

    train_input[encoded_col] = encoder.transform(train_input[categorical_cols])
    test_input[encoded_col] = encoder.transform(test_input[categorical_cols])

    return train_input , test_input , encoded_col

def combine_col(train_input:pd.DataFrame , test_input:pd.DataFrame , train_target:pd.Series  , numeric_cols , encoded_col)-> pd.DataFrame:
    all_cols = list(numeric_cols) + list(encoded_col)
    x_train = train_input[all_cols]
    x_test = test_input[all_cols]

    x_train['Sales'] = train_target
   
    return x_train , x_test

def save_data(x_train:pd.DataFrame , x_test: pd.DataFrame , data_path:str)->pd.DataFrame :
    data_path = os.path.join(data_path , 'second_layer')
    os.makedirs(data_path , exist_ok = True)
    x_train.to_csv(os.path.join(data_path , 'x_merged_train.csv') , index = False)
    x_test.to_csv(os.path.join(data_path , 'x_merged_test.csv') , index = False)

def main():
    try:
        merged_df , merged_test_df = read(merged_path = "layer_data/first_layer/merged.csv", merged_test_path ="layer_data/first_layer/merged_test.csv")
        merged_df = split_date(merged_df)
        merged_test_df = split_date(merged_test_df)
        merged_df = comp_month(merged_df)
        merged_test_df = comp_month(merged_test_df)
       
        train_input , test_input , train_target , numeric_cols , categorical_cols  = get_input_target(merged_df , merged_test_df)
        
        train_input , test_input = fill_comp_distance(train_input , test_input)
        train_input , test_input = impute_standardize(train_input , test_input , numeric_cols)
        train_input , test_input , encoded_col = categorical_preprocess(train_input , test_input , categorical_cols)
        x_train , x_test = combine_col(train_input  , test_input ,train_target , numeric_cols , encoded_col)
        save_data(x_train , x_test , 'layer_data')

    except Exception as e:
        print("Failed to complete the Preprocessing Step:")
        print(e)
        raise

main()








