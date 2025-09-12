from veli import *
from learning_utils import *

def model_loader(model_name, **kwargs):

    
    config = {**kwargs}

    model = veli(input_dim = config['input_dim'],
                    latent_dim = config['latent_dim'],
                    hidden_dim = config['hidden_dim'],
                    unit_var_y = config['unit_var_y'],
                    unit_var_z = config['unit_var_z'],
                    no_relu = config['no_relu']
        ).to(config['device'])
    
    
    return model



def model_testing(config_path, 
                  dataframes, 
                  dataloaders, 
                  error_calculation_range_start = 0, 
                  error_calculation_range_end = float('inf'),
                  return_how = 'single'):
    
        loaded_params = load_hyperparameters(config_path)
        logs_path = './logs/'

        stored_models_path = './trained_models/'
        #     path_to_pretrained = loaded_params['path_to_pretrained']
        path_to_pretrained = os.path.join(stored_models_path,os.path.basename(config_path).split('.json')[0]+'.pth')
        # Hyperparameters
        model_name = loaded_params['model_name']
        hidden_factor = loaded_params['hidden_factor']
        hidden_dim = loaded_params['hidden_dim']
        latent_dim = loaded_params['latent_dim']
        output_hidden = loaded_params.get('output_hidden', None)
        
        unit_var = loaded_params.get('unit_var_z', False)
        unit_var_z = loaded_params.get('unit_var_z', False)
        unit_var_y = loaded_params.get('unit_var_y', False)
        bias = loaded_params.get('bias',True)
        dropout=loaded_params.get('dropout',False)
        no_relu = loaded_params.get('no_relu',False)
        test_log_path = os.path.join(logs_path,os.path.basename(config_path).split('.json')[0],'test_log.txt')
        #     test_log_path = os.path.join(loaded_params['log_path'],'test_log.txt')
        if not os.path.exists(os.path.dirname(test_log_path)):
                os.makedirs(os.path.dirname(test_log_path))
        device = torch.device(loaded_params['device'])

        model = model_loader(model_name = model_name,
                        input_dim = len(next(iter(dataframes.items()))[1].columns)-1,
                        hidden_dim = hidden_dim,
                        hidden_factor = hidden_factor,
                        output_hidden = output_hidden,
                        latent_dim = latent_dim,
                        bias=bias,
                        unit_var = unit_var,
                        unit_var_y = unit_var_y,
                        unit_var_z = unit_var_z,
                        dropout = dropout,
                        no_relu = no_relu,
                        device = device)
        model.load_state_dict(torch.load(path_to_pretrained,weights_only=True))



        show_whole_frame = False # Set to True to see full error dataframes per city during processing
        process_latent_stats = True # Set to True to calculate and print latent stats once

        results_data = [] # List to store results for each city
        print_latent_once = not process_latent_stats # Initialize based on config

        for key, value in dataframes.items():
            if '_lcs' in key:
                city_name = key.replace("_lcs", "")
                if not print_latent_once:
                    log_message(f'--- Calculating Latent Variable Statistics ---',test_log_path)
                    # Assuming infer_to_dataframe, generate_statistics_table are defined elsewhere
                    latent_output_df = infer_to_dataframe(model, value, dataloaders[key], return_mu_var=True, return_z=True)
                    log_message(f"\nStatistics for {'mu'} columns: \n{generate_statistics_table('mu', latent_output_df)}",test_log_path)
                    log_message(f"NOTE: THIS IS NOW VAR, NOT LOGVAR",test_log_path)
                    log_message(f"\nStatistics for {'var'} columns: \n{generate_statistics_table('var', latent_output_df)} \n",test_log_path)
                    log_message(f"\nStatistics for {'z'} columns: \n{generate_statistics_table('z', latent_output_df)} \n",test_log_path)
                    log_message('---------------------------------------------------------------------',test_log_path)
                    print_latent_once = True
                    # Optional: clean up memory if latent_output_df is large and not needed later
                    # del latent_output_df
                    

                # --- Latent Variable Statistics (Optional, prints once) ---


                # --- Inference and Self-Reconstruction ---
                # Assuming infer_to_dataframe is defined elsewhere
                output_df = infer_to_dataframe(model, value, dataloaders[key], return_mu_var=False, return_z=False, skip_reparamtrization=True)

                # Assuming calculate_column_errors is defined elsewhere
                errors = calculate_column_errors(value, output_df)
                self_recon_error = errors.iloc[-1, 1] # Get the specific error value you were printing
                if show_whole_frame:
                    log_message(f'--- Processing City: {city_name} ---',test_log_path)
                    log_message("Self-Reconstruction Error Details:",test_log_path)
                    log_message(errors,test_log_path)


                # --- Prepare Data for Error Metrics vs Reference ---
                # Assuming get_merged, create_average_dataframe, calculate_error_metrics are defined elsewhere
                error_calculation_range_start = 0
                error_calculation_range_end = float('inf')

                test_set = value
                test_ref = dataframes[key.replace('_lcs', '_ref')] # Assumes reference data exists with '_ref' suffix

                # Merge reconstructed output with reference data
                output_testref_merged = get_merged(output_df, test_ref)
                error_output = output_testref_merged[
                    (output_testref_merged['time'] > error_calculation_range_start) &
                    (output_testref_merged['time'] <= error_calculation_range_end)
                ]

                # Merge input data with reference data
                input_testref_merged = get_merged(test_set, test_ref)
                error_input = input_testref_merged[
                    (input_testref_merged['time'] > error_calculation_range_start) &
                    (input_testref_merged['time'] <= error_calculation_range_end)
                ]

                # Define reference columns (excluding 'time')
                reference_columns = [col for col in test_ref.columns if 'time' not in col]

                # 1. Input data vs reference (using 'mean' aggregation)
                how_input = 'mean'
                error_metrics_input = calculate_error_metrics(error_input, reference_columns=reference_columns, how=how_input)
                input_mae_mean = error_metrics_input['MAE'][0] if not error_metrics_input.empty else float('nan')
                if show_whole_frame:
                    log_message(f"Input MAE ({how_input}): {input_mae_mean:.4f}",test_log_path)


                # 2. Reconstructed data vs reference (using 'mean' aggregation)
                how_recon_mean = 'mean'
                error_metrics_recon_mean = calculate_error_metrics(error_output, reference_columns=reference_columns, how=how_recon_mean)
                recon_mae_mean = error_metrics_recon_mean["MAE"].mean() if not error_metrics_recon_mean.empty else float('nan')
                if show_whole_frame:
                    log_message(f"Reconstructed MAE ({how_recon_mean}): {recon_mae_mean:.4f}",test_log_path)
                    log_message(f"Full Recon MAE Metrics ({how_recon_mean}):\n{error_metrics_recon_mean}",test_log_path)

                # 3. Reconstructed data vs reference (using 'single' aggregation)
                how_recon_single = 'single'
                error_metrics_recon_single = calculate_error_metrics(error_output, reference_columns=reference_columns, how=how_recon_single)
                recon_mae_single = error_metrics_recon_single["MAE"].mean() if not error_metrics_recon_single.empty else float('nan')
                if show_whole_frame:
                    log_message(f"Reconstructed MAE ({how_recon_single}): {recon_mae_single:.4f}",test_log_path)
                    log_message(f"Full Recon MAE Metrics ({how_recon_single}):\n{error_metrics_recon_single}",test_log_path)
                    log_message('-------------------------------------------------\n',test_log_path)


                # --- Store Results for this City ---
                results_data.append({
                    'City': city_name,
                    'Self Recon Error': self_recon_error,
                    f'No-model MAE ({how_input})': input_mae_mean,
                    f'Denoise MAE ({how_recon_mean})': recon_mae_mean,
                    f'Denoise MAE ({how_recon_single})': recon_mae_single
                })


        log_message("========================= FINAL RESULTS SUMMARY ==========================================",test_log_path)
        results_df = pd.DataFrame(results_data)
        results_df = results_df.set_index('City') 

        pd.set_option('display.width', 1000)
        pd.set_option('display.max_columns', None)
        pd.set_option('display.float_format', '{:.4f}'.format)

        log_message(results_df,test_log_path)

        log_message("==========================================================================================",test_log_path)
