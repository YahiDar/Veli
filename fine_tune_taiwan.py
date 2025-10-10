'''
Use this script to fine tune a pretrained model to fit the taiwanese out of distribution data. Use the other script (train_veli.py) to train the model on NL data.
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
import sys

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
    help="path to the pre-trained model. the name must match the config file"
)

parser.add_argument(
    "--ood_data",
    required=True,   
    help="path to the folder containing out of distribution data (taiwan)"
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
dataset_path = args.ood_data


print(f'Loading config from: {config_path}')
print(f'Model folder path: {stored_models_path}')
print(f'Logs stored at folder: {logs_path}')
print(f'path to ood data:: {dataset_path}')


print(f'THIS IS HARDCODED: FEEL FREE TO CHANGE IT: Freezing the decoder before training.')
freeze = 'decoder' 



for d in [logs_path]:
    if not os.path.isdir(d):
        print(f'Making directiory: {d}')
        os.makedirs(d, exist_ok=True)


#ALL information are in the config paths. there is NO NEED to hardcode anything.


loaded_params = load_hyperparameters(config_path)
SEED = loaded_params.get('seed_value',1999)

set_seed(SEED)

model_save_path = os.path.join(stored_models_path,os.path.basename(config_path).split('.json')[0]+'.pth')
try:
    pretrained_config_path = loaded_params['pretrained_config_path']
    path_to_pretrained = os.path.join(stored_models_path,os.path.basename(pretrained_config_path).split('.json')[0]+'.pth')
except:
    print('please specifiy pretrained_config_path.')
    sys.exit(1)
train_log_path = os.path.join(logs_path,os.path.basename(config_path).split('.json')[0],'train_log_taiwan.log')


if not os.path.isfile(path_to_pretrained):
    print(f'{path_to_pretrained} does not exist. breaking.')
    sys.exit(1)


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


# dataset_path = loaded_params['dataset_path']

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


model = model_loader(model_name = model_name,
                            input_dim = input_dim,
                            hidden_dim = hidden_dim,
                            latent_dim = latent_dim,
                            no_relu = no_relu,
                            device = device)

if not os.path.exists(os.path.dirname(train_log_path)):
    os.makedirs(os.path.dirname(train_log_path))

print(f'loading pre-trained:{path_to_pretrained}')
model.load_state_dict(torch.load(path_to_pretrained,weights_only=True))
model.train()
print(f'fine-tuned model will be stored at: {model_save_path}')


if freeze == 'encoder':
    for param in model.encoder_z.parameters():
        param.requires_grad = False

    # 2. Freeze prior_net
    for param in model.prior_z.parameters():
        param.requires_grad = False
elif freeze == 'decoder':
    for param in model.inference_y.parameters():
        param.requires_grad = False

    # 2. Freeze prior_net
    for param in model.prior_y.parameters():
        param.requires_grad = False


optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=learning_rate)


scheduler = StepLR(optimizer, step_size=optimizer_step_size, gamma=optimizer_gamma)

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