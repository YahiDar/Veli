'''
Use this script to test a trained model. you can use this script for both datasets.
'''
from model.Veli import *
from model.model_utils import *
from model.model_builders import *
from model.learning_utils import *

import pandas as pd
import sys

import argparse

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # If you are using CUDA, you should set this as well
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print(f'Seed set to: {seed}')


parser = argparse.ArgumentParser(description="Process directory and config arguments.")

parser.add_argument(
    "--config_path",
    default="./configs/Veli.json",   
    help="path to the config file (default: %(default)s)"
)


parser.add_argument(
    "--stored_models_path",
    default="./trained_models/",   
    help="path to the trained models folder (default: %(default)s)"
)


parser.add_argument(
    "--test_ood",
    action="store_true", help="action = True. test on out of distribution data"
)

parser.add_argument(
    "--ood_data", 
    help="path to the folder containing out of distribution data (taiwan)"
)






args = parser.parse_args()

config_path = args.config_path
stored_models_path = args.stored_models_path
test_ood = args.test_ood
ood_data_path = args.ood_data

print(f'Loading config from: {config_path}')
print(f'Model folder path: {stored_models_path}')
print(f'Testing on out of distribution data: {test_ood}')
print(f'path to ood data: {ood_data_path}')

if test_ood and ood_data_path == None:
    print(f'Please specify the directory of the ood data. Exiting.')
    sys.exit(1)

loaded_params = load_hyperparameters(config_path)
SEED = loaded_params.get('seed_value',1999)

set_seed(SEED)

model_save_path = os.path.join(stored_models_path,os.path.basename(config_path).split('.json')[0]+'.pth')
path_to_pretrained = os.path.join(stored_models_path,os.path.basename(config_path).split('.json')[0]+'.pth')

load_pretrained = loaded_params['load_pretrained']

train_split = loaded_params['train_split']
train_suffix = loaded_params['train_suffix']
test_suffix = loaded_params['test_suffix']
shuffle_data_cols = loaded_params.get('shuffle_data_cols',False)
shuffle_cities_order = loaded_params.get('shuffle_cities_order',False)
full_shuffle = loaded_params.get('full_shuffle',False)
mask_value = loaded_params.get('mask_value', -99.0)


fill_hour_rows = loaded_params['fill_hour_rows']

# Hyperparameters
test = loaded_params['test']

model_name = loaded_params['model_name']
loss = loaded_params['loss']
distribution = loaded_params['distribution']


no_relu = loaded_params['no_relu']
hidden_dim = loaded_params['hidden_dim']
latent_dim = loaded_params['latent_dim']
beta_z = loaded_params['beta_z']
beta_y = loaded_params['beta_y']
reconstruction_factor = loaded_params['reconstruction_factor']

shuffle_time_order = loaded_params['shuffle_time_order']
shuffle_sensor_order = loaded_params['shuffle_sensor_order']
reorder_probability = loaded_params['reorder_probability']



batch_size = loaded_params['batch_size']
learning_rate = loaded_params['learning_rate']
optimizer_step_size = loaded_params['optimizer_step_size']
optimizer_gamma = loaded_params['optimizer_gamma']
num_epochs = loaded_params['num_epochs']
clip_gradient = loaded_params.get('clip_gradient',True)


epoch_print_divider = loaded_params['epoch_print_divider']
print_loss = loaded_params['print_loss']
device = torch.device(loaded_params['device'])
model_save_period = loaded_params.get('model_save_period',None)

if test_ood:
    dataset_path = ood_data_path

    test_sets_path = f'{dataset_path}/prepared_ood_datasets/' #lcs stations that have ref near them
    lcs_bulk_store = f'{dataset_path}/ood_data_bulk' #lcs stations that don have ref near them (or at least i did not prepare 

    Taichung1_lcs, Taichung1_ref = load_dataset(test_sets_path, 'Taichung1', shuffle_col = shuffle_data_cols)
    Taichung4_lcs, Taichung4_ref = load_dataset(test_sets_path, 'Taichung4', shuffle_col = shuffle_data_cols)
    Taichung6_lcs, Taichung6_ref = load_dataset(test_sets_path, 'Taichung6', shuffle_col = shuffle_data_cols)
    Tainan1_lcs, Tainan1_ref = load_dataset(test_sets_path, 'Tainan1', shuffle_col = shuffle_data_cols)
    Tainan3_lcs, Tainan3_ref = load_dataset(test_sets_path, 'Tainan3', shuffle_col = shuffle_data_cols)
    Tainan6_lcs, Tainan6_ref = load_dataset(test_sets_path, 'Tainan6', shuffle_col = shuffle_data_cols)
    TaoyuanCity1_lcs, TaoyuanCity1_ref = load_dataset(test_sets_path, 'TaoyuanCity1', shuffle_col = shuffle_data_cols)
    TaoyuanCity3_lcs, TaoyuanCity3_ref = load_dataset(test_sets_path, 'TaoyuanCity3', shuffle_col = shuffle_data_cols)
    TaoyuanCity4_lcs, TaoyuanCity4_ref = load_dataset(test_sets_path, 'TaoyuanCity4', shuffle_col = shuffle_data_cols)
    TaoyuanCity5_lcs, TaoyuanCity5_ref = load_dataset(test_sets_path, 'TaoyuanCity5', shuffle_col = shuffle_data_cols)
    Taipei_lcs, Taipei_ref = load_dataset(test_sets_path, 'Taipei', shuffle_col = shuffle_data_cols)
    Taipei1_lcs, Taipei1_ref = load_dataset(test_sets_path, 'Taipei1', shuffle_col = shuffle_data_cols)

    PuziCity_lcs, PuziCity_ref = load_dataset(test_sets_path, 'PuziCity', shuffle_col = shuffle_data_cols)
    Keelung_lcs, Keelung_ref = load_dataset(test_sets_path, 'Keelung', shuffle_col= shuffle_data_cols)

    dataframes = {
        'Taichung1_lcs': Taichung1_lcs,
        'Taichung1_ref': Taichung1_ref,
        'Taichung4_lcs': Taichung4_lcs,
        'Taichung4_ref': Taichung4_ref,
        'Taichung6_lcs': Taichung6_lcs,
        'Taichung6_ref': Taichung6_ref,
        'Tainan1_lcs': Tainan1_lcs,
        'Tainan1_ref': Tainan1_ref,
        'Tainan3_lcs': Tainan3_lcs,
        'Tainan3_ref': Tainan3_ref,
        'Tainan6_lcs': Tainan6_lcs,
        'Tainan6_ref': Tainan6_ref,
        'Taipei_lcs': Taipei_lcs,
        'Taipei_ref': Taipei_ref,
        'Taipei1_lcs': Taipei1_lcs,
        'Taipei1_ref': Taipei1_ref,
        'TaoyuanCity1_lcs': TaoyuanCity1_lcs,
        'TaoyuanCity1_ref': TaoyuanCity1_ref,
        'TaoyuanCity3_lcs': TaoyuanCity3_lcs,
        'TaoyuanCity3_ref': TaoyuanCity3_ref,
        'TaoyuanCity4_lcs': TaoyuanCity4_lcs,
        'TaoyuanCity4_ref': TaoyuanCity4_ref,
        'TaoyuanCity5_lcs': TaoyuanCity5_lcs,
        'TaoyuanCity5_ref': TaoyuanCity5_ref,
        'PuziCity_lcs': PuziCity_lcs,
        'PuziCity_ref': PuziCity_ref,
        'Keelung_lcs': Keelung_lcs,
        'Keelung_ref': Keelung_ref
        }
    cities = [
        'Taichung1',
        'Taichung4',
        'Taichung6',
        'Tainan1',
        'Tainan3',
        'Tainan6',
        'Taipei1',
        'Taipei',
        'TaoyuanCity1',
        'TaoyuanCity3',
        'TaoyuanCity4',
        'TaoyuanCity5',
        'Keelung',
        'PuziCity']
    
    input_dim = len(Keelung_lcs.columns) - 1

else:
    dataset_path = loaded_params['dataset_path']

    test_sets_path = f'{dataset_path}/pre_prepared_datasets_unfiltered/' #lcs stations that have ref near them
    lcs_bulk_store = f'{dataset_path}/prepared_lcs_bulk' #lcs stations that don have ref near them (or at least i did not prepare 

    rotterdam_lcs, rotterdam_ref = load_dataset(test_sets_path, 'rotterdam', shuffle_col = shuffle_data_cols)
    utrecht_lcs, utrecht_ref = load_dataset(test_sets_path, 'utrecht', shuffle_col = shuffle_data_cols)
    amsterdam_lcs, amsterdam_ref = load_dataset(test_sets_path, 'amsterdam', shuffle_col = shuffle_data_cols)
    groningen_lcs, groningen_ref = load_dataset(test_sets_path, 'groningen', shuffle_col = shuffle_data_cols)
    hague_lcs, hague_ref = load_dataset(test_sets_path, 'hague', shuffle_col = shuffle_data_cols)
    ijmuiden_lcs, ijmuiden_ref = load_dataset(test_sets_path, 'ijmuiden', shuffle_col = shuffle_data_cols)
    nijmegen_lcs, nijmegen_ref = load_dataset(test_sets_path, 'nijmegen', shuffle_col = shuffle_data_cols)


    dataframes = {
        'rotterdam_lcs': rotterdam_lcs,
        'rotterdam_ref': rotterdam_ref,
        'utrecht_lcs': utrecht_lcs,
        'utrecht_ref': utrecht_ref,
        'amsterdam_lcs': amsterdam_lcs,
        'amsterdam_ref': amsterdam_ref,
        'groningen_lcs': groningen_lcs, 
        'groningen_ref': groningen_ref,
        'hague_lcs': hague_lcs, 
        'hague_ref': hague_ref,
        'ijmuiden_lcs': ijmuiden_lcs, 
        'ijmuiden_ref': ijmuiden_ref,
        'nijmegen_lcs': nijmegen_lcs, 
        'nijmegen_ref': nijmegen_ref,
    }

    input_dim = len(rotterdam_lcs.columns) - 1

model = model_loader(model_name = model_name,
                            input_dim = input_dim,
                            hidden_dim = hidden_dim,
                            latent_dim = latent_dim,
                            no_relu = no_relu,
                            device = device)
print('loading_pretrained from path:', path_to_pretrained)
model.load_state_dict(torch.load(path_to_pretrained,weights_only=True))

          
dataloaders = {} 
for key, df_value in dataframes.items():
    if key.endswith('_lcs'):

        dum_loader = create_dataloader(
            df_value,             
            batch_size=batch_size, 
            mask_as_channel= True,
            num_workers=4,         
            pin_memory=True,
            mask_value = mask_value    
        )

        loader_key = key
        dataloaders[loader_key] = dum_loader



weight_by_std = False
return_mu_var = False
mu_var_y = False
return_std = False
reparameterize_y = True
add_noise = False
infer_na = True
results_data = [] # List to store results for each city

for key, value in dataframes.items():
    if '_lcs' in key:
        city_name = key.replace("_lcs", "")

        output_df = infer_to_dataframe(model, 
                                       value, 
                                       dataloaders[key], 
                                       return_z=False, 
                                       return_mu_var=return_mu_var, 
                                       mu_var_y = mu_var_y,
                                       return_std = return_std,
                                       infer_na = infer_na,
                                       reparameterize_y=reparameterize_y,
                                       add_noise = add_noise)
        # print(output_df.iloc[:,1:].min())

        errors = calculate_column_errors(value, output_df)
        self_recon_error = errors.iloc[-1, 1] # Get the specific error value you were printing



        # --- Prepare Data for Error Metrics vs Reference ---
        # Assuming get_merged, create_average_dataframe, calculate_error_metrics are defined elsewhere


        test_set = value
        test_ref = dataframes[key.replace('_lcs', '_ref')] # Assumes reference data exists with '_ref' suffix

        # Merge reconstructed output with reference data
        output_testref_merged = get_merged(output_df, test_ref)
        error_output = output_testref_merged

        # Merge input data with reference data
        input_testref_merged = get_merged(test_set, test_ref)
        error_input = input_testref_merged
        # Define reference columns (excluding 'time')
        reference_columns = [col for col in test_ref.columns if 'time' not in col]

        # 1. Input data vs reference (using 'mean' aggregation)
        how_input = 'mean'
        error_metrics_input = calculate_error_metrics(error_input, reference_columns=reference_columns, how=how_input, weight_by_std = False)
        input_mae_mean = error_metrics_input['MAE'][0] if not error_metrics_input.empty else float('nan')
        input_rmse_mean = error_metrics_input['MSE'][0] if not error_metrics_input.empty else float('nan')

        # 2. Reconstructed data vs reference (using 'mean' aggregation)
        how_recon_mean = 'mean'
        error_metrics_recon_mean = calculate_error_metrics(error_output, reference_columns=reference_columns, how=how_input, weight_by_std = False)
        recon_mae_mean = error_metrics_recon_mean["MAE"].mean() if not error_metrics_recon_mean.empty else float('nan')
        recon_mse_mean = error_metrics_recon_mean["MSE"].mean() if not error_metrics_recon_mean.empty else float('nan')

        # 3. Reconstructed data vs reference (using 'single' aggregation)
        how_recon_single = 'single'
        error_metrics_recon_single = calculate_error_metrics(error_output, reference_columns=reference_columns, how=how_input, weight_by_std = False)
        recon_mae_single = error_metrics_recon_single["MAE"].mean() if not error_metrics_recon_single.empty else float('nan')
        recon_mse_single = error_metrics_recon_single["MSE"].mean() if not error_metrics_recon_single.empty else float('nan')
        
        # --- Store Results for this City ---
        results_data.append({
            'City': city_name,
            'MAE Relative to original LCS': self_recon_error,
            f'No-model MAE ({how_input})': input_mae_mean,
            f'No-model RMSE ({how_input})': input_rmse_mean,
            f'Veli MAE ({how_recon_mean})': recon_mae_mean,
            f'Veli MAE ({how_recon_single})': recon_mae_single,
            f'Veli RMSE ({how_recon_mean})': recon_mse_mean,
            f'Veli RMSE ({how_recon_single})': recon_mse_single,
        })
            
        


print("================================================================= FINAL RESULTS SUMMARY ======================================================================")
results_df = pd.DataFrame(results_data)
results_df = results_df.set_index('City') 

pd.set_option('display.width', 1000)
pd.set_option('display.max_columns', None)
pd.set_option('display.float_format', '{:.4f}'.format)

print(results_df)

print("==============================================================================================================================================================")
