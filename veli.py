import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import StepLR
import pandas as pd
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import random
import pandas as pd




import torch.distributions as dist
import torch.special as sp

from metadata_creation import *
from learning_utils import *
from tensor_creation import *
from model_utils import *



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def init_weights(m):
    if isinstance(m, nn.Linear) or isinstance(m, nn.Conv2d):
        nn.init.normal_(m.weight, mean=0.0, std=0.02)  
        if m.bias is not None:
            nn.init.zeros_(m.bias)



def init_weights_unit(m):
    if isinstance(m, nn.Linear) or isinstance(m, nn.Conv2d):
        nn.init.normal_(m.weight, mean=0.0, std=1)  
        if m.bias is not None:
            nn.init.zeros_(m.bias)



def train_vae(model, 
            train_loader, 
            optimizer, 
            epoch, 
            beta, 
            anneal_beta = False,
            shuffle_sensor_order = False, 
            reorder_probability = 0.3,
            distribution = 'gaussian',
            loss_type = 'mse',
            print_loss = False,
            log_path = None,
            clip_gradient=False,
            main_loss = None,
            diag_factor = 0.05,
            offdiag_factor = 0.1,
            reconstruction_factor = 1.0,
            var_eq = 0,
            var_corr_factor = 0,
            analytical = True,
            p_dist_type = 'Normal',
            q_dist_type = 'Normal',
            loc = 0.0,
            scale = 1.0,
            eigen_decomposition_factor = 0.0, 
            eigen_trace_factor=1.0,
            eigen_det_factor=1.0,
            scheduler = None,
            prior_dip = False,
            beta_y = 1.0,
            zero_mean_factor = 0.0):
    model.train()
    kl_y_total = 0
    kl_z_total = 0
    train_loss = 0
    recon_loss_total = 0
    kl_loss_total = 0
    vareq_loss_total = 0
    var_corr_total = 0
    eigen_decomposition_total = 0
    sensor_noise_mean_loss = 0
    if main_loss == 'dip_i2' or 'dip2' in main_loss:
        dip_loss_total = 0
    elif main_loss == 'dip_i1' or 'dip1' in main_loss:
        dip_i1_loss_total = 0
    for batch_idx, data in enumerate(train_loader):
        # if anneal_beta:
        #     batch_beta = beta * min(1.0,round(batch_idx/len(train_loader),1)+0.1)
        # else: 
        #     batch_beta = beta
        # batch_beta = beta
        if shuffle_sensor_order:
            if random.random() < reorder_probability:
                data = shuffle_sensor(data)
        data = data.to(device)
        # Extract actual data and mask
        
        optimizer.zero_grad()
        
        # Forward pass
        if model.__class__.__name__ == 'iVAE' or model.__class__.__name__ == 'iVAE2' or model.__class__.__name__ == 'iVAE_DH' or model.__class__.__name__ == 'iVAE_DHJ' or model.__class__.__name__ == 'ELI':
            outputs = model(data)
            # print(variance_consistency_penalty(outputs[2]))
        else:
            x = data[:, 0, :]  # Actual data [B, D]
            mask = data[:, 1, :]  # Mask [B, D]
            recon_batch, mu, logvar = model(data)
            # print(variance_consistency_penalty(logvar))
        
 
        # if DEBUG and (batch_idx % 1 == 0):   # only every 50 batches
        # _, z_mean, z_logvar, prior_mean, prior_logvar, _, _, y_prior_mean, y_prior_logvar, y_mean, y_logvar, _, _ = outputs
        # check_nans({
        # # "z_mean":       z_mean,
        # "z_logvar":     z_logvar,
        # "prior_mean":   prior_mean,
        # "prior_logvar": prior_logvar,
        # "y_mean":       y_mean,
        # "y_logvar":     y_logvar,
        # "y_prior_mean": y_prior_mean,
        # "y_prior_logvar": y_prior_logvar,
        # })
        # Calculate loss
        if main_loss == 'iVAE_loss':
            loss, recon_loss, kl_loss, vareq_loss, var_corr_loss, eigen_decomposition = calculate_ivae_loss(outputs, 
                                                            loss_type = loss_type, 
                                                            reconstruction_factor = reconstruction_factor,
                                                            dip = None,
                                                            beta = beta, 
                                                            var_eq = var_eq,
                                                            var_corr_factor = var_corr_factor,
                                                            p_dist_type = p_dist_type,
                                                            q_dist_type = q_dist_type,
                                                            eigen_decomposition_factor = eigen_decomposition_factor, 
                                                            eigen_trace_factor=eigen_trace_factor,
                                                            eigen_det_factor=eigen_det_factor,
                                                            prior_dip = prior_dip)
        elif main_loss == 'iVAE_dh_loss':
            loss, recon_loss, kl_z_loss, kl_y_loss, eigen_decomposition, sensor_noise_loss = calculate_ivae_dh_loss(outputs,
                            reconstruction_factor=reconstruction_factor,
                            beta_z=beta,
                            beta_y=beta_y,
                            eigen_decomposition_factor = eigen_decomposition_factor, 
                            eigen_trace_factor=eigen_trace_factor,
                            eigen_det_factor=eigen_det_factor,
                            loss_type = loss_type,
                            zero_mean_factor = zero_mean_factor,
                            diag_factor = diag_factor,
                            offdiag_factor = offdiag_factor)
            vareq_loss = torch.zeros_like(loss)
            var_corr_loss = torch.zeros_like(loss)
            kl_loss = kl_z_loss + kl_y_loss
        elif main_loss == 'eli_loss':
            loss, recon_loss, kl_z_loss, kl_y_loss, eigen_decomposition, sensor_noise_loss = calculate_eli_loss(outputs,
                            reconstruction_factor=reconstruction_factor,
                            beta_z=beta,
                            beta_y=beta_y,
                            eigen_decomposition_factor = eigen_decomposition_factor, 
                            eigen_trace_factor=eigen_trace_factor,
                            eigen_det_factor=eigen_det_factor,
                            loss_type = loss_type,
                            zero_mean_factor = zero_mean_factor,
                            diag_factor = diag_factor,
                            offdiag_factor = offdiag_factor)
            vareq_loss = torch.zeros_like(loss)
            var_corr_loss = torch.zeros_like(loss)
            kl_loss = kl_z_loss + kl_y_loss
            
            
        elif main_loss == 'dip_i2':
            loss, recon_loss, kl_loss, dip_loss, vareq_loss, var_corr_loss = vae_loss(recon_x = recon_batch, 
                                             x = x, 
                                             mask = mask, 
                                             m = mu, 
                                             l = logvar, 
                                             beta = beta, 
                                            distribution = distribution,
                                            loss_type = loss_type,
                                            main_loss = main_loss,
                                            diag_factor = diag_factor,
                                            offdiag_factor = offdiag_factor,
                                            reconstruction_factor = reconstruction_factor,
                                            var_eq = var_eq,
                                            var_corr_factor = var_corr_factor,
                                            analytical = analytical,
                                            p_dist_type = p_dist_type,
                                            q_dist_type = q_dist_type,
                                            loc = loc,
                                            scale = scale)
        elif main_loss == 'dip_i1':
            loss, recon_loss, kl_loss, dip_i1_loss, vareq_loss, var_corr_loss = vae_loss(recon_x = recon_batch, 
                                             x = x, 
                                             mask = mask, 
                                             m = mu, 
                                             l = logvar, 
                                             beta = beta, 
                                             distribution = distribution,
                                             loss_type = loss_type,
                                             main_loss = main_loss,
                                             diag_factor = diag_factor,
                                             offdiag_factor = offdiag_factor,
                                             reconstruction_factor = reconstruction_factor,
                                             var_eq = var_eq,
                                            var_corr_factor = var_corr_factor,
                                            analytical = analytical,
                                            p_dist_type = p_dist_type,
                                            q_dist_type = q_dist_type,
                                            loc = loc,
                                            scale = scale)
        
        elif main_loss == 'iVAE_dip1_loss':
            loss, recon_loss, kl_loss, dip_i1_loss, vareq_loss, var_corr_loss, eigen_decomposition  = calculate_ivae_loss(outputs, 
                                                            loss_type = loss_type, 
                                                            reconstruction_factor = reconstruction_factor,
                                                            dip = 'dip1',
                                                            beta = beta, 
                                                            diag_factor = diag_factor,
                                                            offdiag_factor = offdiag_factor,
                                                            var_eq = var_eq,
                                                            var_corr_factor = var_corr_factor,
                                                            p_dist_type = p_dist_type,
                                                            q_dist_type = q_dist_type,
                                                            eigen_decomposition_factor = eigen_decomposition_factor, 
                                                            eigen_trace_factor=eigen_trace_factor,
                                                            eigen_det_factor=eigen_det_factor,
                                                            prior_dip = prior_dip)
        elif main_loss == 'iVAE_dip2_loss':
            loss, recon_loss, kl_loss, dip_loss, vareq_loss, var_corr_loss, eigen_decomposition = calculate_ivae_loss(outputs, 
                                                            loss_type = loss_type, 
                                                            reconstruction_factor = reconstruction_factor,
                                                            dip = 'dip2',
                                                            beta = beta, 
                                                            diag_factor = diag_factor,
                                                            offdiag_factor = offdiag_factor,
                                                            var_eq = var_eq,
                                                            var_corr_factor = var_corr_factor,
                                                            p_dist_type = p_dist_type,
                                                            q_dist_type = q_dist_type,
                                                            eigen_decomposition_factor = eigen_decomposition_factor, 
                                                            eigen_trace_factor=eigen_trace_factor,
                                                            eigen_det_factor=eigen_det_factor,
                                                            prior_dip = prior_dip)

        else:
            loss, recon_loss, kl_loss, vareq_loss, var_corr_loss = vae_loss(recon_x = recon_batch, 
                                             x = x, 
                                             mask = mask, 
                                             m = mu, 
                                             l = logvar, 
                                             beta = beta, 
                                             distribution = distribution,
                                             loss_type = loss_type,
                                             main_loss = main_loss,
                                             reconstruction_factor = reconstruction_factor,
                                            var_eq = var_eq,
                                            var_corr_factor = var_corr_factor,
                                            analytical = analytical,
                                            p_dist_type = p_dist_type,
                                            q_dist_type = q_dist_type,
                                            loc = loc,
                                            scale = scale)
        # print(loss, recon_loss, kl_loss, vareq_loss)
        if kl_y_loss is None:
            kl_y_loss = torch.zeros_like(loss)
        if kl_z_loss is None:
            kl_z_loss = kl_loss
        # Backward pass
        
        # with torch.autograd.set_detect_anomaly(True):
        loss.backward()

        if clip_gradient:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
        # Update parameters
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        
        # Track losses
        train_loss += loss.item()
        recon_loss_total += recon_loss.item()
        kl_loss_total += kl_loss.item()
        kl_y_total += kl_y_loss.item()
        kl_z_total += kl_z_loss.item()
        vareq_loss += vareq_loss.item()
        var_corr_total += var_corr_loss.item()
        eigen_decomposition_total += eigen_decomposition.item()
        sensor_noise_mean_loss += sensor_noise_loss.item()
        if main_loss == 'dip_i2'  or 'dip2' in main_loss:
            dip_loss_total += dip_loss.item()
        elif main_loss == 'dip_i1' or 'dip1' in main_loss:
            dip_i1_loss_total += dip_i1_loss.item()
    avg_loss = train_loss / len(train_loader)
    avg_kl_y_total = kl_y_total / len(train_loader)
    avg_kl_z_total = kl_z_total / len(train_loader)
    avg_recon_loss = recon_loss_total / len(train_loader)
    avg_kl_loss = kl_loss_total / len(train_loader)
    avg_vareq_loss = vareq_loss_total / len(train_loader)
    avg_var_corr = var_corr_total / len(train_loader)
    avg_eigen = eigen_decomposition_total / len(train_loader)
    avg_sensor_loss = sensor_noise_mean_loss / len(train_loader)
    if main_loss =='dip_i2' or 'dip2' in main_loss:
        avg_dip_loss = dip_loss_total / len(train_loader)
    elif main_loss == 'dip_i1' or 'dip1' in main_loss:
        avg_dip_i1_loss = dip_i1_loss_total / len(train_loader)
    
    if print_loss:
        if main_loss == 'dip_i2' or 'dip2' in main_loss:
            print(f'====> Epoch: {epoch} Average loss: {avg_loss:.6f} '
                f'(Recon: {avg_recon_loss:.6f}, KL: {avg_kl_loss:.6f}, DIP: {avg_dip_loss:.6f}, VAREQ: {avg_vareq_loss: .6f}, var_corr: {avg_var_corr: .6f}, eigen_loss: {avg_eigen: .6f}, kl_y_loss: {avg_kl_y_total}, kl_z_loss: {avg_kl_z_total}, avg_sensor_loss: {avg_sensor_loss})')
            log_message(f'====> Epoch: {epoch} Average loss: {avg_loss:.6f} '
                f'(Recon: {avg_recon_loss:.6f}, KL: {avg_kl_loss:.6f}), DIP: {avg_dip_loss:.6f}, VAREQ: {avg_vareq_loss: .6f}, var_corr: {avg_var_corr: .6f}, eigen_loss: {avg_eigen: .6f}, kl_y_loss: {avg_kl_y_total}, kl_z_loss: {avg_kl_z_total}, avg_sensor_loss: {avg_sensor_loss})',
                log_path)
        elif main_loss == 'dip_i1' or 'dip1' in main_loss:
            print(f'====> Epoch: {epoch} Average loss: {avg_loss:.6f} '
                f'(Recon: {avg_recon_loss:.6f}, KL: {avg_kl_loss:.6f}, dip_i1: {avg_dip_i1_loss:.6f}, VAREQ: {avg_vareq_loss: .6f}, var_corr: {avg_var_corr: .6f}, eigen_loss: {avg_eigen: .6f}, kl_y_loss: {avg_kl_y_total}, kl_z_loss: {avg_kl_z_total}, avg_sensor_loss: {avg_sensor_loss})')
            log_message(f'====> Epoch: {epoch} Average loss: {avg_loss:.6f} '
                f'(Recon: {avg_recon_loss:.6f}, KL: {avg_kl_loss:.6f}), dip_i1: {avg_dip_i1_loss:.6f}, VAREQ: {avg_vareq_loss: .6f}, var_corr: {avg_var_corr: .6f}, eigen_loss: {avg_eigen: .6f}, kl_y_loss: {avg_kl_y_total}, kl_z_loss: {avg_kl_z_total}, avg_sensor_loss: {avg_sensor_loss})',
                log_path)

        else:
            print(f'====> Epoch: {epoch} Average loss: {avg_loss:.6f} '
                f'(Recon: {avg_recon_loss:.6f}, KL: {avg_kl_loss:.6f}), VAREQ: {avg_vareq_loss: .6f}, var_corr: {avg_var_corr: .6f}, eigen_loss: {avg_eigen: .6f}, kl_y_loss: {avg_kl_y_total}, kl_z_loss: {avg_kl_z_total}, avg_sensor_loss: {avg_sensor_loss})')
            log_message(f'====> Epoch: {epoch} Average loss: {avg_loss:.6f} '
                f'(Recon: {avg_recon_loss:.6f}, KL: {avg_kl_loss:.6f}, VAREQ: {avg_vareq_loss: .6f}, var_corr: {avg_var_corr: .6f}, eigen_loss: {avg_eigen: .6f}, kl_y_loss: {avg_kl_y_total}, kl_z_loss: {avg_kl_z_total}, avg_sensor_loss: {avg_sensor_loss})',
                log_path)

    
    return avg_loss, avg_recon_loss, avg_kl_loss, avg_kl_z_total, avg_kl_y_total






class prior_zu(nn.Module):
    """
    Network to compute parameters of the conditional prior p(z|u).
    Takes auxiliary variable u as input.
    Outputs mean and log-variance for the Gaussian prior.
    """
    def __init__(self, u_dim, z_dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(u_dim, hidden_dim)
        self.fc_mean = nn.Linear(hidden_dim, z_dim)
        self.fc_logvar = nn.Linear(hidden_dim, z_dim)

    def forward(self, u):
        u_flat = u.view(u.size(0), -1)
        hidden = F.relu(self.fc1(u_flat))
        prior_mean = self.fc_mean(hidden)
        prior_logvar = self.fc_logvar(hidden)
        return prior_mean, prior_logvar
    

class variational_zxu(nn.Module):
    """
    Inference network q(z|x, u).
    """
    def __init__(self, x_dim, u_dim, z_dim, hidden_dim, unit_var=False, dropout=False):
        super().__init__()
        self.unit_var = unit_var
        self.dropout = dropout
        self.fc1 = nn.Linear(x_dim + u_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_mean = nn.Linear(hidden_dim, z_dim)
        self.fc_logvar = nn.Linear(hidden_dim, z_dim)

    def forward(self, x, u):
        x_flat = x.view(x.size(0), -1)
        u_flat = u.view(u.size(0), -1)
        inp = torch.cat([x_flat, u_flat], dim=1)
        h = F.relu(self.fc1(inp))
        h = F.relu(self.fc2(h))
        z_mean = self.fc_mean(h)
        min_v, max_v = -5.0, 3.0
        z_logvar = (max_v-min_v)/2 * torch.tanh(self.fc_logvar(h)) + (max_v+min_v)/2
        # z_logvar = self.fc_logvar(h).clamp(min=-2.0,max=3.0)
        # z_logvar = self.fc_logvar(h)
        return z_mean, z_logvar
    



class prior_yzu(nn.Module):
    """
    Generative network p(y|z,u).
    Outputs mean and log-variance for clean signal y.
    """
    def __init__(self, z_dim, y_dim, u_dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(z_dim+u_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_mean = nn.Linear(hidden_dim, y_dim)
        self.fc_logvar = nn.Linear(hidden_dim, y_dim)

    def forward(self, z, u):
        u_flat = u.view(u.size(0), -1)
        inp = torch.cat([z, u_flat], dim=1)
        h = F.relu(self.fc1(inp))
        h = F.relu(self.fc2(h))
        y_mean = self.fc_mean(h)
        y_logvar = self.fc_logvar(h)
        return y_mean, y_logvar
    


class variational_yzxu(nn.Module):
    """
    Inference network q(y|z, x, u).
    """
    def __init__(self, z_dim, x_dim, u_dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(z_dim + x_dim + u_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_mean = nn.Linear(hidden_dim, x_dim)
        self.fc_logvar = nn.Linear(hidden_dim, x_dim)

    def forward(self, z, x, u):
        x_flat = x.view(x.size(0), -1)
        u_flat = u.view(u.size(0), -1)
        inp = torch.cat([z, x_flat, u_flat], dim=1)
        h = F.relu(self.fc1(inp))
        h = F.relu(self.fc2(h))
        y_mean = self.fc_mean(h)
        min_v, max_v = -5.0, 3.0
        y_logvar = (max_v-min_v)/2 * torch.tanh(self.fc_logvar(h)) + (max_v+min_v)/2
        # y_logvar = self.fc_logvar(h).clamp(min=-2.0,max=3.0)

        return y_mean, y_logvar
    


class mu_logvar_sens(nn.Module):
    """
    Sensor model p(x_noise|y,z): outputs bias and log-variance of noise.
    """
    def __init__(self, z_dim, x_dim, hidden_dim, no_relu = False):
        super().__init__()
        self.no_relu = no_relu
        self.fc1 = nn.Linear(z_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, x_dim)
        self.fc_logvar = nn.Linear(hidden_dim, x_dim)

    def forward(self, z):
        if self.no_relu:
            h = self.fc1(z)
            h = self.fc2(h)
        else:
            h = F.relu(self.fc1(z))
            h = F.relu(self.fc2(h))
        mu_sens = self.fc_mu(h)
        logvar_sens = self.fc_logvar(h)
        return mu_sens, logvar_sens
    
class NullDecoderY(nn.Module):
    """A p(y|z)=N(0,I) prior: always returns zeros."""
    def __init__(self, y_dim):
        super().__init__()
        self.y_dim = y_dim
    def forward(self, z, u):
        batch = z.size(0)
        # create (batch, y_dim) zeros on the same device/dtype as z
        zeros = z.new_zeros(batch, self.y_dim)
        return zeros, zeros  # mean=0, logvar=0 ⇒ var=1
    
class NullDecoderZ(nn.Module):
    """A p(z)=N(0,I) prior: always returns zeros."""
    def __init__(self, z_dim):
        super().__init__()
        self.z_dim = z_dim
    def forward(self, dum):
        batch = dum.size(0)
        zeros = dum.new_zeros(batch, self.z_dim)
        return zeros, zeros  
    

class veli(nn.Module):
    def __init__(self, input_dim, latent_dim, hidden_dim, unit_var_y = False, unit_var_z = False, no_relu = False):
        super().__init__()
        self.x_dim = input_dim# = y_dim
        self.u_dim = input_dim # u = ψ in the writing
        self.z_dim = latent_dim
        self.hidden_dim = hidden_dim

        # Networks
        self.encoder_z = variational_zxu(self.x_dim, self.u_dim, self.z_dim, hidden_dim)
        if unit_var_z:
            self.prior_z = NullDecoderZ(self.z_dim)
        else:
            self.prior_z = prior_zu(self.u_dim, self.z_dim, hidden_dim // 2)
        if unit_var_y:
            self.prior_y = NullDecoderY(self.x_dim)
        else:
            self.prior_y = prior_yzu(self.z_dim, self.x_dim, self.u_dim, hidden_dim)
            # self.decoder_y = DecoderY(self.z_dim, self.x_dim, hidden_dim)
        self.inference_y = variational_yzxu(self.z_dim, self.x_dim, self.u_dim, hidden_dim)
        self.sensor_net = mu_logvar_sens(self.z_dim, self.x_dim, hidden_dim, no_relu = no_relu)

    def reparameterize(self, mean, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mean + eps * std

    def forward(self, input_tensor):
        # Split inputs
        x = input_tensor[:, 0, :]  # noisy reading
        u = input_tensor[:, 1, :]  # auxiliary mask, psi

        # Prior on z
        prior_mean, prior_logvar = self.prior_z(u)

        # Encoder for z
        z_mean, z_logvar = self.encoder_z(x, u)
        z = self.reparameterize(z_mean, z_logvar)

        # Generative prior for y: p(y|z)
        # y_prior_mean, y_prior_logvar = self.decoder_y(z)
        # Generative prior for y: p(y|z,u)
        y_prior_mean, y_prior_logvar = self.prior_y(z, u)
        #use prior instead
        # y = self.reparameterize(y_prior_mean, y_prior_logvar)
        
        # Inference network for y: q(y|z,x,u)
        y_mean, y_logvar = self.inference_y(z, x, u)
        y = self.reparameterize(y_mean, y_logvar)

        # Sensor model: p(x_noise|y,z)
        mu_sens, logvar_sens = self.sensor_net(z)
        x_recon = y + mu_sens  # mean of p(x_noise|y,z)

        return x_recon, z_mean, z_logvar, prior_mean, prior_logvar, x, u, y_prior_mean, y_prior_logvar, y_mean, y_logvar, mu_sens, logvar_sens
    



