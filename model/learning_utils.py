
import os
import json
import shutil
from tabulate import tabulate
import re

def log_message(message, log_path):
    with open(log_path, "a") as log_file:
        log_file.write(str(message))
        log_file.write("\n")

def load_hyperparameters(config_path):
    """
    Load hyperparameters from a JSON configuration file.
    
    Args:
        config_path (str): Path to the JSON configuration file.
    
    Returns:
        dict: A dictionary of hyperparameters with their corresponding values.
    """
    with open(config_path, 'r') as config_file:
        hyperparameters = json.load(config_file)
    
    # Dynamically create variables in the global namespace
    globals().update(hyperparameters)
    
    return hyperparameters



def move_cfg(config_path, destination='testing_done'):
    """
    non-integral
    Move a config file to either 'testing_done' or 'storage' directory and modify its JSON content.
    
    Parameters:
    - config_path (str): Full path to the source config file
    - destination (str, optional): Destination directory.
      Choices are 'testing_done' or 'storage'.
      Defaults to 'testing_done'.
    
    Returns:
    - str: Full path to the moved config file
    """
    # Validate destination
    valid_destinations = ['testing_done', 'storage']
    if destination not in valid_destinations:
        raise ValueError(f"Destination must be one of {valid_destinations}")
    
    # Base directory for configs
    base_config_dir = os.path.dirname(os.path.dirname(config_path))
    
    # Full path to destination directory
    dest_dir = os.path.join(base_config_dir, destination)
    
    # Filename of the config
    filename = os.path.basename(config_path)
    
    # Destination path
    dest_path = os.path.join(dest_dir, filename)
    
    # Read the config file content
    with open(config_path, 'r') as f:
        file_content = f.read()
    
    # Parse JSON and modify required keys

    config_data = json.loads(file_content)
    config_data['load_pretrained'] = True
    config_data['save_model_bool'] = False
    if 'fine_tune' in config_data:  
        modified_content = re.sub(
        r'"fine_tune":\s*\w+',
        '"fine_tune": false',
            re.sub(
        r'"load_pretrained":\s*\w+',
        '"load_pretrained": true',
        re.sub(
            r'"save_model_bool":\s*\w+',
            '"save_model_bool": false',
            file_content
        )
    )    
)
    else:
        modified_content = re.sub(
        r'"load_pretrained":\s*\w+',
        '"load_pretrained": true',
        re.sub(
            r'"save_model_bool":\s*\w+',
            '"save_model_bool": false',
            file_content
        )
    )
    
    # Move the file
    shutil.move(config_path, dest_path)
    
    # Write modified config to the new location
    with open(dest_path, 'w') as f:
        f.write(modified_content)

    print(f'moved to {os.path.abspath(dest_path)}')
    
    return dest_path


def generate_statistics_table(latent, output_df):
    column_list = [col for col in output_df.columns if col.startswith(latent) and col[len(latent):].isdigit()]
    table_data = []
    
    for col in column_list:  # Sorting numerically by N
        table_data.append([
            col,
            output_df[col].min(),
            output_df[col].max(),
            output_df[col].mean(),
            output_df[col].median(),
            output_df[col].std()
        ])

    if column_list:
        # Compute overall statistics across all columns in the group
        combined_data = output_df[column_list].stack()  # Flatten all values into a single series
        table_data.append([
            f"Overall {latent}",
            combined_data.min(),
            combined_data.max(),
            combined_data.mean(),
            combined_data.median(),
            combined_data.std()
        ])

    headers = ["Column", "Min", "Max", "Mean", "Median", "Std Dev"]
    return tabulate(table_data, headers=headers, tablefmt="grid")
