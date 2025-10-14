import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import pandas as pd




from model.learning_utils import *
from model.tensor_creation import *
from model.model_utils import *

'''
Disclaimer: You will see in the model building us using 'u' to refer to 'psi' in the paper. they are identical.

'''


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
            beta_z = 1.0, 
            beta_y = 1.0,
            reconstruction_factor = 1.0,
            reorder_probability = 0.5,
            loss_type = 'huber',
            print_loss = True,
            clip_gradient=True,
            train_log_path = None):
    model.train()
    kl_y_total = 0
    kl_z_total = 0
    train_loss = 0
    recon_loss_total = 0
    kl_loss_total = 0
    for batch_idx, data in enumerate(train_loader):
        #shuffle sensor order - make it more generalizble.
        if random.random() < reorder_probability:
            data = shuffle_sensor(data)
        data = data.to(device)
        # Extract actual data and mask
        
        optimizer.zero_grad()
        
        #forward pass
        outputs = model(data)
        
 
        loss, recon_loss, kl_z_loss, kl_y_loss = calculate_elbo(outputs,
                        reconstruction_factor=reconstruction_factor,
                        beta_z=beta_z,
                        beta_y=beta_y,
                        loss_type = loss_type)
        # total loss has the factors multiplied.
        #kl_z_loss and kl_y_loss are the raw value without multiplyin gwith betas.

        kl_loss = kl_z_loss + kl_y_loss
            
        
        # with torch.autograd.set_detect_anomaly(True):
        loss.backward()

        if clip_gradient:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
        # Update parameters
        optimizer.step()
        
        # Track losses
        train_loss += loss.item()
        recon_loss_total += recon_loss.item()
        kl_loss_total += kl_loss.item()
        kl_y_total += kl_y_loss.item()
        kl_z_total += kl_z_loss.item()
    avg_loss = train_loss / len(train_loader)
    avg_kl_y_total = kl_y_total / len(train_loader)
    avg_kl_z_total = kl_z_total / len(train_loader)
    avg_recon_loss = recon_loss_total / len(train_loader)
    avg_kl_loss = kl_loss_total / len(train_loader)
    
    if print_loss:
       
        print(f'====> Epoch: {epoch} Average loss: {avg_loss:.6f} '
            f'(Recon: {avg_recon_loss:.6f}, KL: {avg_kl_loss:.6f}), kl_y_loss: {avg_kl_y_total}, kl_z_loss: {avg_kl_z_total})')
        
    log_message(f'====> Epoch: {epoch} Average loss: {avg_loss:.6f} '
        f'(Recon: {avg_recon_loss:.6f}, KL: {avg_kl_loss:.6f}), kl_y_loss: {avg_kl_y_total}, kl_z_loss: {avg_kl_z_total})', log_path=train_log_path)

    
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
        min_v, max_v = -5.0, 3.0 #clamping to make sure it doesn't break.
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
    

class Veli(nn.Module):
    def __init__(self, input_dim, latent_dim, hidden_dim,  no_relu = False):
        super().__init__()
        self.x_dim = input_dim# = y_dim
        self.u_dim = input_dim # u = ψ in the writing
        self.z_dim = latent_dim
        self.hidden_dim = hidden_dim

        # Networks
        self.encoder_z = variational_zxu(self.x_dim, self.u_dim, self.z_dim, hidden_dim)
        self.prior_z = prior_zu(self.u_dim, self.z_dim, hidden_dim // 2)
      
        self.prior_y = prior_yzu(self.z_dim, self.x_dim, self.u_dim, hidden_dim)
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

        # Generative prior for y: p(y|z,u)
        y_prior_mean, y_prior_logvar = self.prior_y(z, u)
        y_mean, y_logvar = self.inference_y(z, x, u)
        y = self.reparameterize(y_mean, y_logvar)

        # Sensor model: p(x_noise|y,z)
        mu_sens, logvar_sens = self.sensor_net(z)
        x_recon = y + mu_sens  # mean of p(x_noise|y,z)

        return x_recon, z_mean, z_logvar, prior_mean, prior_logvar, x, u, y_prior_mean, y_prior_logvar, y_mean, y_logvar, mu_sens, logvar_sens
    



