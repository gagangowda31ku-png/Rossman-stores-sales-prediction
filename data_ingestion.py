import pandas as pd
import os
import warnings
import numpy as np


def loader_data(train_dir : str , store_dir : str , test_dir)-> pd.DataFrame:
    try:
        ross_df = pd.read_csv(train_dir , low_memory = False)
        store_df = pd.read_csv(store_dir , low_memory = False)
        test_df = pd.read_csv(test_dir , low_memory = False)
        return ross_df, store_df , test_df
    except pd.errors.ParserError as e:
        print(f"Failed to pase the given ncsv file")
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

def process(ross_df: pd.DataFrame ,store_df: pd.DataFrame , test_df: pd.DataFrame)-> pd.DataFrame:
    try:
        merged_df = ross_df.merge(store_df , on = 'Store' , how = 'left')
        merged_test_df = test_df.merge(store_df , on = 'Store' , how = 'left') 

        merged_df = merged_df[merged_df.Open == 1].copy()
        merged_df.dropna(subset = ['Sales'] , inplace = True)

        merged_test_df = merged_test_df[merged_test_df.Open == 1].copy()

        merged_df = merged_df.sample(2000 , random_state = 42)
        merged_test_df = merged_test_df.sample(200 , random_state = 42)
     


           
        return merged_df , merged_test_df
 
    except KeyError as e:
        print(e)
        raise
    except Exception as e:
        print(f"Error: {e}")
        raise

def save_data(merged_df: pd.DataFrame , merged_test_df: pd.DataFrame , data_path: str):
    try:
        data_path = os.path.join(data_path , 'first_layer')
        os.makedirs(data_path , exist_ok = True)

        merged_df.to_csv(os.path.join(data_path , 'merged.csv'), index = False)
        merged_test_df.to_csv(os.path.join(data_path , 'merged_test.csv') , index = False)
    except Exception as e:
        print("Unexpexted Error occured while Saving The data")
        print(e)
        raise
def main():
    try:
        ross_df , store_df , test_df = loader_data(train_dir = "train.csv" , store_dir = "store.csv" , test_dir = "test.csv")

        merged_df , merged_test_df = process(ross_df , store_df , test_df)
        save_data(merged_df , merged_test_df , 'layer_data')
    except Exception as e:
        print("Failed to complete the file loader Process")
        print(e)
        raise
main()

    


 




    

