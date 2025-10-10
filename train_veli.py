'''
Use this script to train a model from scratch on european (NL) data. use the other (fine_tune_taiwan.py) script to fine tune it for taiwan.
'''
from model.Veli import *
from model.model_utils import *
from model.model_builders import *
import random
import os
from model.learning_utils import *
import warnings
import time
from datetime import datetime
import torch
from torch import optim
from torch.optim.lr_scheduler import StepLR

import argparse

warnings.filterwarnings("ignore")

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
    "--logs_path",
    default="./logs/",   
    help="path to the logs folder (default: %(default)s)"
)


args = parser.parse_args()

config_path = args.config_path
stored_models_path = args.stored_models_path
logs_path = args.logs_path

print(f'Loading config from: {config_path}')
print(f'Model folder path: {stored_models_path}')
print(f'Logs stored at folder: {logs_path}')


for d in [stored_models_path, logs_path]:
    if not os.path.isdir(d):
        print(f'Making directiory: {d}')
        os.makedirs(d, exist_ok=True)


#ALL information are in the config paths. there is NO NEED to hardcode anything.


loaded_params = load_hyperparameters(config_path)
SEED = loaded_params.get('seed_value',1999)

set_seed(SEED)

model_save_path = os.path.join(stored_models_path,os.path.basename(config_path).split('.json')[0]+'.pth')
path_to_pretrained = os.path.join(stored_models_path,os.path.basename(config_path).split('.json')[0]+'.pth')
train_log_path = os.path.join(logs_path,os.path.basename(config_path).split('.json')[0],'train_log.log')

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


dataset_path = loaded_params['dataset_path']

test_sets_path = f'{dataset_path}/pre_prepared_datasets_unfiltered/' #lcs stations that have ref near them
lcs_bulk_store = f'{dataset_path}/prepared_lcs_bulk' #lcs stations that don have ref near them (or at least i did not prepare 


if test == True:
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


#this adds back the hours that have no data (replaces it with NA)
    if fill_hour_rows:
        for key, df_value in dataframes.items():
            if key.endswith('_lcs'):
                dataframes[key] = fill_missing_hours(df_value)

train_set = merge_bulk_csv(lcs_bulk_store, shuffle_col = shuffle_data_cols, shuffle_cities_order=True)


if full_shuffle:
    print('Fully shuffling')
    train_set = train_set.sample(frac=1).reset_index(drop=True)

    # Reset the 'time' column to go from 0 to len(df)-1
    train_set['time'] = np.arange(len(train_set))

input_dim = len(train_set.columns) - 1 

train_size = len(train_set)

train_df = train_set.iloc[:train_size]
val_df = train_set.iloc[train_size:]
#CODE to run with validation set IS NOT UP TO DATE - it might crash.
print(f"Training samples: {len(train_df)}, Validation samples: {len(val_df)}")
fixed_col_name = 'time'

             
if test == True:
                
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
                

        
        train_loader, val_loader = prepare_data(train_df,
                                            val_df,
                                            batch_size = batch_size,
        mask_value = mask_value)
        

else:
    train_loader, val_loader = prepare_data(train_df,
                                            val_df,
                                            batch_size = batch_size,
        mask_value = mask_value)



model = model_loader(model_name = model_name,
                            input_dim = input_dim,
                            hidden_dim = hidden_dim,
                            latent_dim = latent_dim,
                            no_relu = no_relu,
                            device = device)

if not os.path.exists(os.path.dirname(train_log_path)):
    os.makedirs(os.path.dirname(train_log_path))

if load_pretrained:
    print('loading_pretrained:')
    model.load_state_dict(torch.load(path_to_pretrained,weights_only=True))



print(f'Architecture: {model}\nHyperparameters:\nEpochs - {num_epochs}\nClip Gradient - {clip_gradient}\n Beta_z - {beta_z}\n Beta_y - {beta_y}\nLoss - {loss}\nLearning Rate - {learning_rate}\nOptimizerStep - {optimizer_step_size}\nOptimizer Gamma - {optimizer_gamma}\nBatch Size - {batch_size}\nShuffle cols - {shuffle_data_cols}')

log_message(f'Architecture: {model}\nHyperparameters:\nEpochs - {num_epochs}\nClip Gradient - {clip_gradient}\n Beta_z - {beta_z}\n Beta_y - {beta_y}\nLoss - {loss}\nLearning Rate - {learning_rate}\nOptimizerStep - {optimizer_step_size}\nOptimizer Gamma - {optimizer_gamma}\nBatch Size - {batch_size}\nShuffle cols - {shuffle_data_cols}',log_path=train_log_path)


optimizer = optim.Adam(model.parameters(), lr=learning_rate)


scheduler = StepLR(optimizer, step_size=optimizer_step_size, gamma=optimizer_gamma)
if 'init_gaussian' in config_path:
    model.apply(init_weights_unit)
else:
    model.apply(init_weights)
    
history = {
    'train_loss': [],
    'train_recon_loss': [],
    'train_kl_loss': [],
    'val_loss': [],
    'val_recon_loss': [],
    'val_kl_loss': []
}

start_time = time.time()  # Start time tracking
print(f'Starting time: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
# Training loop
for epoch in range(1, num_epochs + 1):

    if epoch % epoch_print_divider == 0:
        log_message(f'starting epoch #{epoch}',log_path=train_log_path)
        print(f'starting epoch #{epoch}')
        
    if shuffle_time_order:
        epoch_data = torch.utils.data.DataLoader(
                                                train_loader.dataset,
                                                batch_size=train_loader.batch_size,
                                                shuffle=shuffle_time_order,  # This enables shuffling
                                                num_workers=train_loader.num_workers if hasattr(train_loader, 'num_workers') else 0
                                            ) 
    else:
        epoch_data = train_loader
    
    avg_loss, avg_recon_loss, avg_kl_loss, avg_kl_z_total, avg_kl_y_total = train_vae(model = model,
    train_loader = train_loader, 
    optimizer = optimizer,
    epoch = epoch, 
    beta_z=beta_z,
    beta_y=beta_y,
    reconstruction_factor = reconstruction_factor,
    reorder_probability = reorder_probability,
    loss_type = loss,
    print_loss = print_loss,
    clip_gradient = clip_gradient,
    train_log_path = train_log_path)
    
    scheduler.step()
    
    if model_save_period is not None:
        if epoch % model_save_period == 0 and num_epochs != epoch:
            model.eval()
            save_model(model,os.path.join(stored_models_path,os.path.basename(config_path).split('.json')[0]+f'_epoch_{epoch}.pth'))


            model.train()


time.time() - start_time

print(f'Ending time: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}.\nModel running time: {time.time() - start_time}')

del start_time


save_model(model,model_save_path)

if test:

    print(f' Testing now: {config_path}')
    model_testing(config_path,
                    dataframes = dataframes,
                    dataloaders = dataloaders,
                    stored_models_path = stored_models_path,
                    logs_path = logs_path 
                ) 

