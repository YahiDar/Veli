import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.distributions as dist
from torch.distributions import Normal, kl_divergence
import torch.special as sp

from metadata_creation import *
from tensor_creation import *

import numpy as np
import pandas as pd
import random
import re


import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch



def masked_loss(recon_x, x, mask, loss_type='mse', delta=1.0, return_mean = True):
    """
    Calculate loss only for non-NA values (where mask is 1) using PyTorch's loss functions
    
    Parameters:
    recon_x: [B, D] reconstruction output
    x: [B, D] original data
    mask: [B, D] binary mask (1 for valid entries, 0 for NA)
    loss_type: str, one of 'mse', 'l1', 'huber'
    delta: float, threshold for Huber loss
    
    Returns:
    Masked loss normalized by the number of valid entries
    """
    if loss_type == 'mse':
        # Mean Squared Error
        criterion = nn.MSELoss(reduction='none')
    elif loss_type == 'l1':
        # L1/MAE Loss
        criterion = nn.L1Loss(reduction='none')
    elif loss_type == 'huber':
        # Huber Loss
        criterion = nn.HuberLoss(reduction='none', delta=delta)
    else:
        raise ValueError(f"Unsupported loss type: {loss_type}. Choose from 'mse', 'l1', 'huber'")
    
    # Calculate element-wise loss
    loss = criterion(recon_x, x)
    
    # Apply mask to consider only valid entries
    masked_loss = loss * mask
    if return_mean:
    # Normalize by the number of valid entries
        return masked_loss.sum() / (mask.sum() + 1e-8)
    return masked_loss








def calculate_elbo(model_outputs,
                            reconstruction_factor=1.0,
                            beta_z=1.0,
                            beta_y=1.0,
                            loss_type = 'huber'
                            ):
    """
    Computes the negative ELBO for the extended Veli with dual-latent inference.

    Args:
        model_outputs (dict): Output from veli.forward(), containing:
            'x_recon',           # mean of p(x_noise|y,z)
            'z_mean', 'z_logvar',
            'prior_mean', 'prior_logvar',
            'y_prior_mean', 'y_prior_logvar',
            'y_mean', 'y_logvar',
            'sensor_logvar'      # log-variance of sensor noise
        x_original (Tensor): Original noisy sensor readings, shape [B, d].
        u_mask (Tensor): Observation mask (1 for observed, 0 for missing), shape [B, d].
        reconstruction_factor (float): Weight on the reconstruction term.
        beta_z (float): Weight on the z-KL term.
        beta_y (float): Weight on the y-KL term.

    Returns:
        torch.Tensor: Scalar loss (negative ELBO).
    """
    # Unpack
    x_recon, z_mean, z_logvar, prior_mean, prior_logvar, x_original, u_mask, y_prior_mean, y_prior_logvar, y_mean, y_logvar, mu_sens, logvar_sens = model_outputs
    
    if loss_type == 'SE':
        sq_err = u_mask * (x_original - x_recon)**2 # = x_original - (y_mean + mu_sens)
        recon_elem = 0.5 * (sq_err / logvar_sens.exp().clamp(min=1e-6) + logvar_sens + torch.tensor(math.log(2*math.pi), device=logvar_sens.device, dtype=logvar_sens.dtype))
    elif loss_type == 'studentT':
        recon_elem = student_t_recon_loss(x_original,x_recon, logvar_sens, 3)
    else:
        recon_elem = 0.5 * (masked_loss(x_recon, x_original, mask=u_mask, loss_type=loss_type,return_mean=False)/ (logvar_sens.exp().clamp(min=1e-6)) + logvar_sens + torch.tensor(math.log(2*math.pi), device=logvar_sens.device, dtype=logvar_sens.dtype))

    recon_loss =  recon_elem.sum(dim=1).mean() 

    Qy = dist.Normal(loc=y_mean, scale=torch.exp(0.5 * y_logvar))
    Py = dist.Normal(loc=y_prior_mean, scale=torch.exp(0.5 * y_prior_logvar))
    kl_y = dist.kl_divergence(Qy, Py).sum(dim=1).mean() 
    Qz = dist.Normal(loc=z_mean, scale=torch.exp(0.5 * z_logvar))
    Pz = dist.Normal(loc=prior_mean, scale=torch.exp(0.5 * prior_logvar))
    kl_z = dist.kl_divergence(Qz, Pz).sum(dim=1).mean() 
    

    sensor_noise_mean_loss = torch.tensor([0], device=z_mean.device)


    total_loss = recon_loss * reconstruction_factor + kl_y * beta_y + kl_z * beta_z 
    return  total_loss, recon_loss, kl_z, kl_y,


def student_t_recon_loss(x, mu, logvar, nu):
    """
    x:       (batch, D) observed
    mu:      (batch, D) predicted mean = y + mu_sens
    logvar:  (batch, D) = log(sigma^2)
    nu:      degrees of freedom (scalar)
    """
    sigma = (0.5 * logvar).exp().clamp(min=1e-6)   # σ = sqrt(exp(logvar))
    # 1) scale penalty: log σ
    term1 = torch.log(sigma)                     # shape (batch, D)
    # 2) heavy-tailed error:
    #    (ν+1)/2 * log(1 + ((x-mu)^2) / (ν * σ^2))
    sq_err = (x - mu).pow(2)
    denom  = nu * sigma.pow(2)
    term2  = 0.5 * (nu + 1) * torch.log1p(sq_err / denom)
    # 3) sum over D dims
    total_per_dim = term1 + term2
    return total_per_dim


def shuffle_sensor(data):
    """
    Shuffle the third dimension of a tensor with shape [batch_size, channels, seq_len]
    while keeping the same shuffle pattern for all channels.
    
    Args:
        data: PyTorch tensor of shape [batch_size, channels, seq_len]
        
    Returns:
        Tensor with shuffled third dimension
    """
    idx = torch.randperm(data.size(2))
    x = torch.zeros_like(data)
    x = data[:,:,idx]
    
    return x



def infer_to_dataframe(model, 
                       original_df, 
                       inference_loader, 
                       return_mu_var=False,
                       mu_var_y = False,
                       unit_gaussian = False,
                       return_var = True,
                       return_z = False, 
                       infer_na = False,
                       skip_reparamtrization = False,
                       return_std = False,
                       reparameterize_y=False,
                       add_noise = False):
    # Initialize an empty list to collect outputs
    all_outputs = []
    all_mu = []
    all_logvar = []
    if return_z:
        all_z = []
    device = next(model.parameters()).device
    model.eval()
    # Loop through the validation data loader
    for batch_idx, data in enumerate(inference_loader):
        data = data.to(device)
        
        # Get model outputs


        with torch.no_grad():
            x_recon, mu, logvar, prior_mean, prior_logvar, x, u, y_prior_mean, y_prior_logvar, y_mean, y_logvar, mu_sens, logvar_sens = model(data)
        
        std = torch.exp(0.5 * y_logvar)
        eps = torch.randn_like(std)
        if reparameterize_y:
            out = y_mean + eps * std
        else:
            out = y_mean
        if add_noise:
            assert not reparameterize_y, "parameterize_y has to be false."
            # std_noise = torch.exp(0.5 * logvar_sens)
            # eps_noise = torch.randn_like(std_noise)
            # out = out + mu_sens + eps_noise * std_noise
            out = out + mu_sens
        if return_z:
            z = model.reparameterize(mu, logvar)
            

        
        # Extract the binary mask (where 0 indicates NaN in original data)
        mask = data[:, 1, :]  # Shape: [batch_size, time_steps]
        
        # Step 1: Replace values with NaN where mask is 0
        # First convert to numpy for easier handling
        mu_np = mu.cpu().detach().numpy() 
        if mu_var_y:
            logvar_np = y_logvar.cpu().detach().numpy()
        else:

            mu_np = mu.cpu().detach().numpy() 
            logvar_np = logvar.cpu().detach().numpy() 
        output_np = out.cpu().detach().numpy()  # Shape: [batch_size, 1, time_steps]
        

        # Apply mask - set to NaN where mask is 0
        mask_np = mask.cpu().numpy()
        if not infer_na:
            output_np[mask_np == 0] = np.nan
        
        if return_z:
            z_np = z.cpu().detach().numpy()
            all_z.append(z_np)
        # Save the processed batch output
        all_outputs.append(output_np)

        all_logvar.append(logvar_np)
        if not mu_var_y:
            all_mu.append(mu_np)
            full_mu= np.concatenate(all_mu, axis=0)

    # Step 2: Concatenate all batches
    full_output = np.concatenate(all_outputs, axis=0)
    full_var = np.concatenate(all_logvar, axis=0)
    if return_z:
        full_z = np.concatenate(all_z, axis=0)
    if return_var:
        if return_std:
            full_var = np.exp(0.5*full_var)
        else:
            full_var = np.exp(full_var)

    # Step 3: Create a DataFrame using the time column and column names from val_df
    # Assuming val_df has a time column and other relevant columns

    # Get the number of samples in the validation set
    val_samples = len(original_df)

    # Make sure our concatenated output has the same number of rows
    # If there's a mismatch, we need to truncate or pad
    if full_output.shape[0] > val_samples:
        full_output = full_output[:val_samples]
    elif full_output.shape[0] < val_samples:
        # Handle the case with fewer outputs than expected
        # This could happen if the last batch is incomplete
        padding = np.full((val_samples - full_output.shape[0], full_output.shape[1]), np.nan)
        full_output = np.concatenate([full_output, padding], axis=0)

    # Create DataFrame
    # First, extract the time column from val_df
    time_column = original_df.index if original_df.index.name == 'time' else original_df['time']

    # Get column names (excluding time if it's in columns)
    feature_columns = [col for col in original_df.columns if col != 'time']

    # Create the output DataFrame
    output_df = pd.DataFrame(
        data=full_output,
        index=time_column,
        columns=feature_columns
    )
    if original_df.index.name != 'time':
        output_df.reset_index(drop=False, inplace=True)
    if return_mu_var:
        if len(full_var.shape) == 1:
            dim = 1
        else:
            dim = full_var.shape[1]
        if not mu_var_y:
            for i in range(dim):
                output_df[f'mu{i}'] = pd.DataFrame(full_mu[:,i])
            
        for i in range(full_var.shape[1]):
            output_df[f'var{i}'] = pd.DataFrame(full_var[:,i])
    if return_z:
        if len(full_z.shape) == 1:
            dim = 1
        else:
            dim = full_z.shape[1]
        for i in range(dim):
            output_df[f'z{i}'] = pd.DataFrame(full_z[:,i])

    # Reset index if time was not originally the index
    
    return output_df





def calculate_column_errors(df_true, df_pred, exclude_cols=['time']):
    """
    Calculate MAE and MSE for each column between two dataframes.
    
    Parameters:
    -----------
    df_true : pandas.DataFrame
        The ground truth dataframe
    df_pred : pandas.DataFrame
        The predicted values dataframe
    exclude_cols : list
        Column names to exclude from error calculation (e.g., 'time')
        
    Returns:
    --------
    pandas.DataFrame
        DataFrame with MAE and MSE for each column
    """
    # Ensure both dataframes have the same columns
    common_cols = [col for col in df_true.columns if col in df_pred.columns and col not in exclude_cols]
    
    # Initialize results dictionary
    results = {
        'column': [],
        'MAE': [],
        'MSE': []
    }
    
    # Calculate errors for each column
    for col in common_cols:
        # Get values, dropping any rows where either dataframe has NaN
        true_vals = df_true[col].values
        pred_vals = df_pred[col].values
        
        # Create a mask for non-NaN values in both arrays
        valid_mask = ~(np.isnan(true_vals) | np.isnan(pred_vals))
        
        # Filter values using the mask
        true_valid = true_vals[valid_mask]
        pred_valid = pred_vals[valid_mask]
        
        # Skip columns with no valid data
        if len(true_valid) == 0:
            continue
        
        # Calculate MAE
        mae = np.mean(np.abs(true_valid - pred_valid))
        
        # Calculate MSE
        mse = np.mean((true_valid - pred_valid) ** 2)
        
        # Add to results
        results['column'].append(col)
        results['MAE'].append(mae)
        results['MSE'].append(mse)
    
    # Create DataFrame from results
    error_df = pd.DataFrame(results)
    
    # Add a row for overall average errors
    overall_mae = np.mean(error_df['MAE'])
    overall_mse = np.mean(error_df['MSE'])
    
    # Add a summary row for overall metrics
    error_df.loc[len(error_df)] = ['Overall Average', overall_mae, overall_mse]
    
    return error_df




def calculate_error_metrics(df, 
                            reference_columns=None, 
                            how='single', 
                            mape_limit = 2, 
                            rmse = True, 
                            weight_by_std = False,
                            mre_threshold = 10):
    """
    Calculate MAE, MSE, and MAPE for each column in the DataFrame compared to
    the average of the reference columns, ignoring any NaN values in either
    the reference average or comparison column.

    Args:
        df (pd.DataFrame): Pandas DataFrame containing the data.
        reference_columns (list, optional): List of names of the reference
            columns to average and compare against. Defaults to None.
        how (str, optional): Method for handling multiple columns.
            - 'single': Calculate metrics for each column individually against the reference.
            - 'mean': Calculate the average of all non-reference columns first,
                      then measure error w.r.t reference (requires create_average_dataframe).
            Defaults to 'single'.

    Returns:
        pd.DataFrame: DataFrame with MAE, MSE, and MAPE values for each
                      column compared to the reference average.

    Raises:
        ValueError: If no reference columns are provided or if a reference
                    column is not found in the DataFrame.
    """

    # --- Input Validation ---
    if reference_columns is None or len(reference_columns) == 0:
        raise ValueError("At least one reference column must be provided")

    for ref_col in reference_columns:
        if ref_col not in df.columns:
            raise ValueError(f"Reference column '{ref_col}' not found in DataFrame")

    # --- Data Preparation ---
    # Create a copy to avoid modifying the original DataFrame
    df_copy = df.copy()

    # Handle the 'mean' calculation method if specified
    if how == 'mean':
        # Note: Ensure create_average_dataframe is correctly implemented
        # This part assumes create_average_dataframe modifies df_copy appropriately
        # or returns a DataFrame suitable for comparison.
        # The placeholder above might need adjustment based on its actual behavior.
        df_copy = create_average_dataframe(df_copy, reference_columns, weight_by_std = weight_by_std)
        # After averaging, we need a single column to compare against the reference
        # Adjust this logic based on the output of create_average_dataframe
        # For now, assuming it creates an 'average_all' column:
        comparison_columns = ['avg_of_columns'] if 'avg_of_columns' in df_copy.columns else []
        if not comparison_columns:
             print("Warning: 'mean' mode selected, but no averaged column found after create_average_dataframe. Check implementation.")


    # Calculate the average of reference columns
    if len(reference_columns) == 1:
        reference_avg_col = reference_columns[0]
    else:
        reference_avg_col = '_reference_average_'
        # Calculate row-wise mean of reference columns, skipping NaNs
        df_copy[reference_avg_col] = df_copy[reference_columns].mean(axis=1, skipna=True)

    # --- Metric Calculation ---
    # Initialize results dictionary including MAPE
    results = {'Column': [], 'MAE': [], 'MSE': [], 'Valid_Points': []}

    # Determine which columns to calculate metrics for
    if how == 'single':
        columns_to_process = df_copy.columns
    elif how == 'mean':
        # Use the result from create_average_dataframe (adjust as needed)
        columns_to_process = comparison_columns
    else:
         raise ValueError(f"Invalid value for 'how': {how}. Choose 'single' or 'mean'.")


    # Iterate through columns to compare against the reference average
    for column in columns_to_process:
        # Skip reference columns, the calculated average, and non-data columns like 'time'
        if column in reference_columns or column == reference_avg_col or column == 'time' or 'var' in column:
            continue

        # Create a mask for non-NaN values in both the reference and current column
        valid_mask = ~(df_copy[reference_avg_col].isna() | df_copy[column].isna())

        # Count valid data points
        valid_points = valid_mask.sum()

        # If no valid points, record NaNs for metrics
        if valid_points == 0:
            results['Column'].append(column)
            results['MAE'].append(np.nan)
            results['MSE'].append(np.nan)
            results['Valid_Points'].append(0)
            continue

        # Get valid values from both columns using the mask
        reference_valid = df_copy.loc[valid_mask, reference_avg_col].values
        column_valid = df_copy.loc[valid_mask, column].values

        # --- Calculate MAE and MSE ---
        mae = np.mean(np.abs(column_valid - reference_valid))
      
        
        if rmse:
            mse = np.sqrt(np.mean(np.square(column_valid - reference_valid)))
        else:
            mse = np.mean(np.square(column_valid - reference_valid))



        # --- Store Results ---
        results['Column'].append(column)
        results['MAE'].append(mae)
        results['MSE'].append(mse)
        results['Valid_Points'].append(valid_points)

    # --- Final Output ---
    # Convert results dictionary to a Pandas DataFrame
    results_df = pd.DataFrame(results)

    # Sort DataFrame by column name for consistent output
    results_df = results_df.sort_values(by='Column').reset_index(drop=True)

    # Optional: Set display format for floating-point numbers
    pd.set_option('display.float_format', '{:.5f}'.format)

    return results_df

# Example Usage (requires a sample DataFrame 'df')
# Assuming df is a pandas DataFrame with columns like 'time', 'ref1', 'ref2', 'colA', 'colB'
# df = pd.DataFrame(...) # Load or create your data here
# reference_cols = ['ref1', 'ref2']
# error_metrics_df = calculate_error_metrics(df, reference_columns=reference_cols, how='single')
# print(error_metrics_df)


def create_average_dataframe(df, 
                             reference_column, 
                             time_column='time',
                             weight_by_std=False):
    # validate inputs
    for col in reference_column:
        if col not in df.columns:
            raise ValueError(f"Reference column '{col}' not found")
    if time_column not in df.columns:
        raise ValueError(f"Time column '{time_column}' not found")

    time_cols = [c for c in df.columns if 'time' in c.lower()]
    exclude = set(reference_column + time_cols)
    var_cols_all = [c for c in df.columns if re.fullmatch(r'var\d+', c)]
    meas_cols = [c for c in df.columns if c not in exclude and c not in var_cols_all]
    if not meas_cols:
        raise ValueError("No measurement columns found to average")

    result_df = pd.DataFrame({time_column: df[time_column]})

    if not weight_by_std:
        result_df['avg_of_columns'] = df[meas_cols].mean(axis=1, skipna=True)

    else:
        # expect var0..varN
        expected_vars = [f'var{i}' for i in range(len(meas_cols))]
        missing = [v for v in expected_vars if v not in df.columns]
        if missing:
            raise ValueError(f"Missing variance columns: {missing}")

        # pull arrays
        vals_arr  = df[meas_cols].to_numpy(dtype=float)     # shape (rows, M)
        vars_arr  = df[expected_vars].to_numpy(dtype=float)  # same shape

        stds_arr  = np.sqrt(vars_arr)
        weights_arr = 1.0 / stds_arr

        # mask of valid entries
        valid = (~np.isnan(vals_arr)) & (~np.isnan(weights_arr))

        # detect any zero‐std rows (won’t affect you if your min std is 0.87)
        zero_std_rows = (stds_arr == 0).any(axis=1)

        avg = np.empty(df.shape[0], dtype=float)
        avg.fill(np.nan)

        # perfect‐sensor rows (if any)
        if zero_std_rows.any():
            # average only the zero‐std sensors
            perfect = np.where(stds_arr == 0, vals_arr, np.nan)
            avg[zero_std_rows] = np.nanmean(perfect[zero_std_rows, :], axis=1)

        # normal rows
        normal = ~zero_std_rows
        if normal.any():
            weighted_vals = vals_arr * weights_arr
            sum_wv = np.nansum(weighted_vals * valid, axis=1)
            sum_w  = np.nansum(weights_arr * valid, axis=1)
            avg[normal] = sum_wv[normal] / sum_w[normal]

        result_df['avg_of_columns'] = avg

    # reattach reference(s)
    for col in reference_column:
        result_df[col] = df[col]

    pd.set_option('display.float_format', '{:.6f}'.format)
    return result_df



# Assuming you have:
# - mu: list of numpy arrays, each of shape (1,2)
# - selected_points: DataFrame with columns 'time', 10 sensor columns, and 'color'

def sample_input_and_latent(error_output, model, 
                            n=10,
                            latent_mu = ['mu1','mu2'],
                            latent_var = ['var1','var2'],
                            return_var = True,
                            infer_na = False,
                            mask_value = -99.0,
                            add_noise = False):
    """
    Select n points from error_output, pass them through the model,
    and visualize the results.
    
    Args:
        error_output (pd.DataFrame): DataFrame containing error outputs
        model (torch.nn.Module): Model that returns (output, mu, logvar)
        n (int): Number of points to sample
    """

    error_output=error_output.reset_index(drop=True)
    # 1. Choose n random points from the dataframe
    indices = random.sample(range(len(error_output)), n)
    indices.sort()
    # selected_points = error_output.iloc[indices].copy()
    colors = plt.cm.tab10(np.linspace(0, 1, n))
    # selected_points['color'] = [tuple(color) for color in colors]
    
    # 2. Create dataloader for the selected points
    dataloader = create_dataloader(
        error_output,  # Remove color column before creating dataloader
        
        mask_as_channel=True,
        batch_size=64,
                                mask_value = mask_value
    )
    output_df = infer_to_dataframe(model, error_output, dataloader, True, return_var = return_var, infer_na = infer_na, add_noise = add_noise)
    mu_values = output_df[latent_mu].to_numpy()[indices]
    logvar_values = output_df[latent_var].to_numpy()[indices]
    output_df = output_df.drop(columns=latent_mu+latent_var)
    output_df = output_df.iloc[indices]
    selected_points = error_output.iloc[indices].drop(columns=['time']).reset_index(drop=True)

    output_df = output_df.drop(columns=['time']).reset_index(drop=True)
    selected_points['color'] = [tuple(color) for color in colors]
    output_df['color'] = selected_points['color']
    
    return mu_values, logvar_values, selected_points, output_df

    
    
'''
edit to make it return the output as well??
'''



def plot_sensors_mu_and_outputs(mu, selected_points, outputs, probability = 1.0, mu_var_size = 2, marker = 'o', hide_non_na = False, variable_name = 'mu'):
    '''
    mu can also be logvar if same dimension
    '''
    # Extract sensor columns (assuming they're all columns except 'time' and 'color')
    sensor_columns = [col for col in selected_points.columns if col not in ['time', 'color']]
    num_sensors = len(sensor_columns)
    # Create a figure with three subplots
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(24, 6), gridspec_kw={'wspace': 0.3})
    
    marker_size = 30
    # Choose which sensor to use for connections (using the first one)
    connection_sensor = sensor_columns[-1]
    
    # First subplot: Input sensor values over time
    sensor_points = []  # Store coordinates for each sensor point
    emergency_pointi = None
    emergency_point = None
    for idx, row in selected_points.iterrows():
        time = selected_points.index[idx]
        # Get color from the DataFrame
        point_color = row['color']
        
        # If color is stored as string, convert it to RGB
        if isinstance(point_color, str):
            # Handle different string formats
            if point_color.startswith('rgb'):
                rgb_values = point_color.strip('rgb()').split(',')
                point_color = [float(v)/255 for v in rgb_values]
            elif point_color.startswith('#'):
                point_color = mcolors.hex2color(point_color)
        
            # Plot each sensor value at this time point
        for color_i, sensor in enumerate(sensor_columns):
            scale = np.linspace(1.0, 0.1, num_sensors)[color_i]
            adjusted_color = tuple([scale*x for x in point_color])
            if marker == 'numbers':
                ax1.scatter(time, row[sensor], color=adjusted_color, s=30, zorder=3, marker=f'${color_i}$')

            else:
                ax1.scatter(time, row[sensor], color=adjusted_color, s=30, zorder=3, marker=marker)

            if not pd.isna(row[sensor]):
                emergency_pointi = row[sensor]
            # Store coordinates of the connection sensor points
            if sensor == connection_sensor: #this should be edited to be honest - it gives nans which is bad :)
                if pd.isna(row[sensor]):
                    sensor_points.append((time, emergency_pointi, point_color))
                else:
                    sensor_points.append((time, row[sensor], point_color))
            # Store coordinates of the connection sensor points
    
    # Second subplot: mu points
    if mu_var_size == 2:
        mu_points = []  # Store coordinates for mu points
        
        for idx, (mu_point, row) in enumerate(zip(mu, selected_points.itertuples())):
            point_color = row.color
            
            # Convert color if needed (same as above)
            if isinstance(point_color, str):
                if point_color.startswith('rgb'):
                    rgb_values = point_color.strip('rgb()').split(',')
                    point_color = [float(v)/255 for v in rgb_values]
                elif point_color.startswith('#'):
                    point_color = mcolors.hex2color(point_color)
            
            # Plot the mu point
    
            ax2.scatter(mu_point[0], mu_point[1], color=point_color, s=50, zorder=3)
            mu_points.append((mu_point[0], mu_point[1]))
    else:
        for idx, (mu_point, row) in enumerate(zip(mu, selected_points.itertuples())):

            time = selected_points.index[idx]
            point_color = row.color
            
            # Convert color if needed (same as above)
            if isinstance(point_color, str):
                if point_color.startswith('rgb'):
                    rgb_values = point_color.strip('rgb()').split(',')
                    point_color = [float(v)/255 for v in rgb_values]
                elif point_color.startswith('#'):
                    point_color = mcolors.hex2color(point_color)
            
            # Plot the mu point

            for color_i, point in enumerate(mu_point):
                if hide_non_na and not pd.isna(row[color_i+1]):
                    marker_size = 0.5
                else:
                    marker_size = 50
                
                scale = np.linspace(1.0, 0.1, num_sensors)[color_i]
                adjusted_color = tuple([scale*x for x in point_color])
                if marker =='numbers':
                    ax2.scatter(time, point, color=adjusted_color, s=marker_size, zorder=3, marker=f'${color_i}$')
                
                else:
                    ax2.scatter(time, point, color=adjusted_color, s=marker_size, zorder=3, marker=marker)

    
    # Third subplot: Output sensor values over time
    output_points = []  # Store coordinates for each output sensor point
    
    for idx, row in outputs.iterrows():
        time = outputs.index[idx]
        # Get color from the DataFrame (assuming it has the same structure as selected_points)
        point_color = row['color']
        
        # If color is stored as string, convert it to RGB
        if isinstance(point_color, str):
            # Handle different string formats
            if point_color.startswith('rgb'):
                rgb_values = point_color.strip('rgb()').split(',')
                point_color = [float(v)/255 for v in rgb_values]
            elif point_color.startswith('#'):
                point_color = mcolors.hex2color(point_color)
        
        # Plot each sensor value at this time point
        for color_i, sensor in enumerate(sensor_columns):
            scale = np.linspace(1.0, 0.1, num_sensors)[color_i]
            adjusted_color = tuple([scale*x for x in point_color])
            if marker == 'numbers':
                point = ax3.scatter(time, row[sensor], color=adjusted_color, s=30, zorder=3, marker=f'${color_i}$')
            
            else:
                point = ax3.scatter(time, row[sensor], color=adjusted_color, s=30, zorder=3, marker=marker)
            
            if not pd.isna(row[sensor]):
                emergency_point = row[sensor]
            # Store coordinates of the connection sensor points
            if sensor == connection_sensor: #this should be edited to be honest - it gives nans which is bad :)
                if pd.isna(row[sensor]):
                    output_points.append((time, emergency_point, point_color))
                else:
                    output_points.append((time, row[sensor], point_color))

    if mu_var_size == 2:
        for i, ((time, sensor_val, color), (mu_x, mu_y)) in enumerate(zip(sensor_points, mu_points)):
            # if pd.isna(sensor_val):
            #         sensor_val = 0
            con = ConnectionPatch(
                xyA=(time, sensor_val), coordsA=ax1.transData,
                xyB=(mu_x, mu_y), coordsB=ax2.transData,
                color=color, linestyle='--', alpha=0.6
            )
            fig.add_artist(con)

        # Create connecting lines from mu to outputs using ConnectionPatch
        for i, ((mu_x, mu_y), (time, output_val, color)) in enumerate(zip(mu_points, output_points)):
            # if pd.isna(output_val):
            #     return output_points
            con = ConnectionPatch(
                xyA=(mu_x, mu_y), coordsA=ax2.transData,
                xyB=(time, output_val), coordsB=ax3.transData,
                color=color, linestyle='--', alpha=0.6
            )
            fig.add_artist(con)
    
    # Customize the first subplot (inputs)
    ax1.set_xlabel('Time (order of happening)')
    ax1.set_ylabel('Sensor Value')
    ax1.set_title('Input Sensor Values')
    ax1.grid(True, linestyle='--', alpha=0.7)

    # Customize the second subplot (mu)
    ax2.set_xlabel('Time (order of happening)')
    ax2.set_ylabel(variable_name)
    ax2.set_title(f'Selected Points in {variable_name} Space')
    ax2.grid(True, linestyle='--', alpha=0.7)

    # Customize the third subplot (outputs)
    ax3.set_xlabel('Time (order of happening)')
    ax3.set_ylabel('Sensor Value')
    ax3.set_title('Output Sensor Values')
    ax3.grid(True, linestyle='--', alpha=0.7)

    # Adjust layout
    # plt.tight_layout()
    
    return fig, (ax1, ax2, ax3)





def save_model(model, path):
    torch.save(model.state_dict(), path)



def get_mu_logvar(model, data_point, return_var = False):
    if len(data_point.shape) != 3:
        data_point = data_point.unsqueeze(0)


    mu, logvar = model.encoder_z(data_point[:,0,:],data_point[:,1,:])

    if return_var:
        return mu, torch.exp(logvar)
    return mu, logvar

def infer_from_z(model, z, data_point = None):
    if len(z.shape) != 2:
        z = z.unsqueeze(0)
        
    if data_point is not None:
        x = data_point[:,0,:]
        u = data_point[:,1,:]


    y_mean, _ = model.inference_y(z, x, u)
    return y_mean
    
    
    



# def skip_reparameterization(model, m, l, out_only = True):
#     if out_only:
#         return model.decode(m)
#     return model.decode(m), m, l



def fill_missing_hours(df: pd.DataFrame, time_col: str = 'time') -> pd.DataFrame:
    """
    Ensure that `df` has one row for every hour between its min and max `time_col` values.
    Missing hours are inserted with NaNs in all other columns.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame which must contain an integer‐epoch column named `time_col`.
    time_col : str, default 'time'
        Name of the epoch‐seconds column in df.

    Returns
    -------
    pd.DataFrame
        A new DataFrame sorted by `time_col`, with no gaps in hourly timestamps.
    """

    # 2) Build the full hourly index from min to max
    start, end = df[time_col].iloc[0], df[time_col].iloc[-1]
    full_times = np.arange(start, end + 3600, 3600)

    # 3) Create a DataFrame of the full time series
    full_df = pd.DataFrame({time_col: full_times})

    # 4) Merge original onto full, so missing times get NaNs
    merged = full_df.merge(df, on=time_col, how='left')

    return merged

