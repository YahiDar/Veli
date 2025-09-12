import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import random
import os
from utils.geoutils import *
# from metadata_creation import *
import metadata_creation

STATIONS_WITHIN_GRIDS = load_json_file(f'{os.path.dirname(metadata_creation.ROOT)}/metadata/stations_within_grids/stations_within_grids_5000.json')
# SEED = 1999
''' DATASET 1 WITH VAL '' '''
'''
Create dataset1 and 2 are 'fixed' datasets - do NOT change

'''
def load_dataset(path, city, shuffle_col = False):
    #So far, implemented cities are: 
    #implemented_cities = ['rotterdam', 'utrecht', 'amsterdam', 'groningen', 'hague', 'ijmuiden', 'nijmegen']
    
    if city == 'rotterdam':
        final_path_lcs = os.path.join(path,'main_rotterdam','lcs.csv')
        final_path_ref = os.path.join(path,'main_rotterdam','ref.csv')
    elif city == 'utrecht':
        final_path_lcs = os.path.join(path,'main_utrecht','lcs.csv')
        final_path_ref = os.path.join(path,'main_utrecht','ref.csv')
    else:
        file_list_lcs = [k for k in os.listdir(path) if city in k and 'lcs' in k]
        file_list_ref = [k for k in os.listdir(path) if city in k and 'ref' in k]
        final_path_lcs = os.path.join(path,next((f for f in file_list_lcs if f.split('_')[0] == city), None))
        final_path_ref = os.path.join(path,next((f for f in file_list_ref if f.split('_')[0] == city), None))

    
    if not shuffle_col:
        return pd.read_csv(final_path_lcs), pd.read_csv(final_path_ref)
    lcs = pd.read_csv(final_path_lcs)
    ref = pd.read_csv(final_path_ref)
    columns = list(lcs.columns)
    time_position = columns.index('time')

# Remove 'time' column for shuffling
    columns.remove('time')

    # Shuffle the remaining columns
    np.random.shuffle(columns)

    # Re-insert the time column at its original position
    columns.insert(time_position, 'time')

    # Reorder the DataFrame
    shuffled_df = lcs[columns]
    return shuffled_df, ref
    

def get_merged(dataset, reference):
    return dataset.merge(reference, on='time', how='left')




class DataFrameDataset(Dataset):
    """
    Dataset class to convert a pandas DataFrame to PyTorch tensors with masking for NaN values.
    
    Args:
        df (pd.DataFrame): Input DataFrame
        time_col (str, optional): Name of the time column to exclude. Defaults to None.
        mask_as_channel (bool, optional): Whether to include the mask as an extra channel
                                         in the input tensor. Defaults to False.
    """
    def __init__(self, df, time_col=None, time_col_name = 'time', mask_as_channel=False, mask_value = 99.0):
        self.df = df.copy()
        self.mask_as_channel = mask_as_channel
        self.mask_value = mask_value
        
        # Exclude time column if specified
        if time_col is None and time_col_name in self.df.columns:

            self.df = self.df.drop(columns=[time_col_name])
            
        # Convert to float32 for better compatibility with PyTorch
        self.df = self.df.astype(np.float32)
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        # Get row as numpy array
        row = self.df.iloc[idx].values
        
        # Create mask (1 for valid values, 0 for NaN)
        mask = (~np.isnan(row)).astype(np.float32)
        
        # Fill NaN values with 0 (or any other appropriate value)
        row = np.nan_to_num(row, nan=self.mask_value)
        
        # Convert to PyTorch tensors
        row_tensor = torch.tensor(row, dtype=torch.float32)
        mask_tensor = torch.tensor(mask, dtype=torch.float32)
        
        if self.mask_as_channel:
            # Stack as [data, mask] if mask is a channel
            # This will result in a tensor of shape (2, num_features)
            return torch.stack([row_tensor, mask_tensor])
        else:
            # Return as separate tensors
            return row_tensor, mask_tensor

def create_dataloader(
    df, 
    batch_size=32, 
    shuffle=None, 
    time_col=None, 
    time_col_name='time',
    mask_as_channel=False, 
    num_workers=0,
    pin_memory=False,
    mask_value = -99.0
):
    """
    Create a PyTorch DataLoader from a DataFrame.
    
    Args:
        df (pd.DataFrame): Input DataFrame
        batch_size (int, optional): Batch size. Defaults to 32.
        shuffle (bool, optional): Whether to shuffle the data. Defaults to True.
        time_col (str, optional): Name of the time column to exclude. Defaults to None.
        mask_as_channel (bool, optional): Whether to include the mask as an extra channel. Defaults to False.
        num_workers (int, optional): Number of workers for data loading. Defaults to 0.
        pin_memory (bool, optional): Whether to pin memory for faster GPU transfer. Defaults to False.
    
    Returns:
        torch.utils.data.DataLoader: DataLoader for the DataFrame
    """
    dataset = DataFrameDataset(df, time_col=time_col, time_col_name=time_col_name, mask_as_channel=mask_as_channel, mask_value = mask_value)
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    return dataloader


def prepare_data(train_df,
                 val_df,
                 test_set = None,
                 batch_size = 64,
                 shuffle = False,
                 time_col_name = 'time',
                 mask_as_channel = True,
                 mask_value = -99.0):
# Create dataloaders with mask as channel
    train_loader = create_dataloader(
        train_df, 
        batch_size=batch_size, 
        shuffle=shuffle,  # No shuffling to maintain time order
        time_col_name=time_col_name,
        mask_as_channel=mask_as_channel,  # Set to True to match veli input expectation [B, 2, D]
        num_workers=4,
        pin_memory=True,
        mask_value = mask_value
    )

    val_loader = create_dataloader(
        val_df, 
        batch_size=batch_size, 
        shuffle=shuffle,  # No shuffling to maintain time order
        time_col_name=time_col_name,
        mask_as_channel=mask_as_channel,  # Set to True to match veli input expectation [B, 2, D]
        num_workers=4,
            pin_memory=True,
        mask_value = mask_value
        )

    if test_set is not None:
        test_loader = create_dataloader(
            test_set, 
            batch_size=batch_size, 
            shuffle=shuffle,  # No shuffling to maintain time order
            time_col_name=time_col_name,
            mask_as_channel=mask_as_channel,  # Set to True to match veli input expectation [B, 2, D]
            num_workers=4,
                pin_memory=True,
        mask_value = mask_value
            )
        return train_loader, val_loader, test_loader
    return train_loader, val_loader


def merge_dataframes(dataframes_dict, 
                     exclude_city="amsterdam", 
                     suffix="_lcs", 
                     cities = ['rotterdam', 'utrecht', 'amsterdam', 'groningen', 'hague', 'ijmuiden', 'nijmegen'],
                     shuffle_cities_order = False):
    """
    Merge dataframes with a specific suffix, excluding a specified city.
    
    Parameters:
    -----------
    dataframes_dict : dict
        Dictionary containing all dataframes with keys as dataframe names
    exclude_city : str
        City to exclude from merging
    suffix : str
        Suffix to filter dataframes (e.g., "_lcs" or "_ref")
    num_cols : int
        Number of data columns in the original dataframes (excluding time)
        
    Returns:
    --------
    pandas.DataFrame
        Merged dataframe with dummy time index and standardized column names
    """
    # Get the list of cities to include
    cities_to_include = [city for city in cities if city != exclude_city]
    
    if shuffle_cities_order:
        random.shuffle(cities_to_include)
    # Get the dataframes to merge
    dfs_to_merge = []
    for city in cities_to_include:
        df_name = f"{city}{suffix}"
        if df_name in dataframes_dict:
            dfs_to_merge.append(dataframes_dict[df_name])
    
    if not dfs_to_merge:
        raise ValueError(f"No dataframes found with suffix {suffix} excluding {exclude_city}")
    num_cols= len(dataframes_dict[exclude_city+suffix].columns)-1
    # Create standardized column names
    standardized_cols = ['time'] + [f'col{i+1}' for i in range(num_cols)]
    
    # Initialize an empty result dataframe with the standardized columns
    result = pd.DataFrame(columns=standardized_cols)
    
    # Initialize dummy time index
    current_time_idx = 0
    
    # Process each dataframe
    for df in dfs_to_merge:
        # Create a copy to avoid modifying the original
        df_copy = df.copy()
        
        # Get data columns (excluding time)
        data_cols = [col for col in df_copy.columns if col != 'time']
        
        # Ensure we're only taking the correct number of columns
        if len(data_cols) < num_cols:
            raise ValueError(f"Expected {num_cols} data columns but found {len(data_cols)}")
        
        # Select only the first num_cols data columns to ensure consistent shape
        data_cols = data_cols[:num_cols]
        
        # Create a new dataframe with standardized column names
        new_df = pd.DataFrame()
        
        # Replace time with dummy index
        new_df['time'] = range(current_time_idx, current_time_idx + len(df_copy))
        current_time_idx += len(df_copy)
        
        # Copy data columns with standardized names
        for i, col in enumerate(data_cols):
            new_df[f'col{i+1}'] = df_copy[col].values
        
        # Append to result
        result = pd.concat([result, new_df], ignore_index=True)
    
    return result


def merge_bulk_csv(directory_path, shuffle_col=False, shuffle_cities_order = False, exclude_cities = []):
    """
    Merge CSV files from a specified directory with the following requirements:
    1. Vertically stack all CSV files
    2. Replace time column with a continuous dummy index
    3. Rename columns to generic names while maintaining original column order
       unless shuffle_col is True, in which case columns (except 'time') are shuffled
    
    Parameters:
    -----------
    directory_path : str
        Path to the directory containing CSV files
    shuffle_col : bool, default=False
        If True, shuffle the position of all columns except 'time'
        
    Returns:
    --------
    pandas.DataFrame
        Merged DataFrame with renamed columns and continuous index
    """
    # List all CSV files in the directory
    csv_files = [f for f in os.listdir(directory_path) if f.endswith('.csv') and f.split('_')[0] not in exclude_cities]
    # print(len(csv_files))
    if shuffle_cities_order:
        random.shuffle(csv_files)
    # Validate that there are CSV files to process
    if not csv_files:
        raise ValueError(f"No CSV files found in directory: {directory_path}")
    
    # List to store individual DataFrames
    dataframes = []
    
    # Continuous row index tracker
    current_row_index = 0
    
    # Process each CSV file
    for csv_file in sorted(csv_files): # Sort to ensure consistent order
        file_path = os.path.join(directory_path, csv_file)
        
        # Read the CSV file
        df = pd.read_csv(file_path)
        
        # Validate that the DataFrame has 11 columns (time + 10 others)
        # if len(df.columns) != 11:
        #     raise ValueError(f"File {csv_file} does not have 11 columns as expected")
        
        # Create a new dummy index column
        df['time'] = range(current_row_index, current_row_index + len(df))
        current_row_index += len(df)
        
        # Generate column names
        columns_except_time = [col for col in df.columns if col != 'time']
        
        # If shuffle_col is True, shuffle the non-time columns
        if shuffle_col:
            random.shuffle(columns_except_time)
        
        # Create new column order with 'time' first, followed by other columns
        new_column_order = ['time'] + columns_except_time
        
        # Rearrange columns according to new order
        df = df[new_column_order]
        
        # Rename columns to generic names
        new_column_names = ['time'] + [f'col{i}' for i in range(1, len(columns_except_time)+1)]
        df.columns = new_column_names
        
        # Append to list of DataFrames
        dataframes.append(df)
    
    # Concatenate all DataFrames vertically
    merged_df = pd.concat(dataframes, ignore_index=True)
    
    return merged_df
# def process_all_dataframes(dataframes_dict, exclude_city="amsterdam", num_cols=10):
#     """
#     Process all dataframes, merging _lcs and _ref separately.
    
#     Parameters:
#     -----------
#     dataframes_dict : dict
#         Dictionary containing all dataframes with keys as dataframe names
#     exclude_city : str
#         City to exclude from merging
#     num_cols : int
#         Number of data columns in the original dataframes (excluding time)
        
#     Returns:
#     --------
#     tuple
#         (merged_lcs_df, merged_ref_df)
#     """
#     merged_lcs = merge_dataframes(dataframes_dict, exclude_city=exclude_city, suffix="_lcs")
#     # merged_ref = merge_dataframes(dataframes_dict, exclude_city=exclude_city, suffix="_ref")
    
#     return merged_lcs



def inject_na(df: pd.DataFrame,
              k: int,
              time_col: str = 'time',
              random_state: int = 1999) -> pd.DataFrame:
    """
    Return a copy of df in which each row has at least k missing values.
    If a row already has >= k NAs, it is left as is. Otherwise we randomly
    choose additional non-NA entries (excluding the time column) to set to NA
    until the row has exactly k NAs.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe. Must contain a column named time_col.
    k : int
        Minimum number of NAs per row after injection.
    time_col : str
        Name of column to exclude from random NA injection.
    random_state : int, optional
        Seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        A new dataframe with injected NAs.
    """
    k = k+1
    # Work on a copy
    df2 = df.copy()
    # cols eligible for injection
    cols = [c for c in df2.columns if c != time_col]
    
    # raw NumPy array of values
    arr = df2[cols].to_numpy()
    # boolean mask of existing NAs
    mask_missing = np.isnan(arr)
    
    # count per‐row existing NAs and compute how many more we need
    current_nas = mask_missing.sum(axis=1)                           # shape (n_rows,)
    max_candidates = arr.shape[1] - current_nas                       # non‐NA slots
    need = np.clip(k - current_nas, 0, max_candidates)               # how many to inject per row
    
    # generate uniform randoms and “disable” existing NAs by setting them to 1.0
    rng = np.random.default_rng(random_state)
    rand = rng.random(size=arr.shape)
    rand[mask_missing] = 1.0
    
    # prepare a boolean mask of where we will inject
    inject = np.zeros_like(arr, dtype=bool)
    
    # for each distinct need > 0, do a batch partition
    for m in np.unique(need):
        if m <= 0:
            continue
        rows = np.flatnonzero(need == m)
        sub = rand[rows, :]                                         # shape (n_rows_m, n_cols)
        # find the m-th smallest value in each row (zero-indexed => m-1)
        thresh = np.partition(sub, m-1, axis=1)[:, m-1]             # shape (n_rows_m,)
        # mark exactly m positions (the ones whose random < thresh)
        inject[rows, :] = sub < thresh[:, None]
    
    # apply the injections
    arr[inject] = np.nan
    df2[cols] = arr
    return df2