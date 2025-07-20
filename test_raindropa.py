import time
import torch
import argparse
import torch.nn as nn
from torch.utils.data import DataLoader
from val_data_functions import ValData
from utils import validation, validation_val
import os
import numpy as np
import random
from transweather_model import Transweather
import psutil

if __name__ == '__main__':
    # --- Parse hyper-parameters  --- #
    parser = argparse.ArgumentParser(description='Hyper-parameters for network')
    parser.add_argument('-val_batch_size', help='Set the validation/test batch size', default=1, type=int)
    parser.add_argument('-exp_name', help='directory for saving the networks of the experiment', type=str)
    parser.add_argument('-seed', help='set random seed', default=19, type=int)
    args = parser.parse_args()

    val_batch_size = args.val_batch_size
    exp_name = args.exp_name

    #set seed
    seed = args.seed
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)
        random.seed(seed) 
        print(f'Seed:\t{seed}')

    # --- Set category-specific hyper-parameters  --- #
    val_data_dir = './data/my_test/'

    # --- Gpu device --- #
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # --- Validation data loader --- #
    val_filename = 'my_image_list.txt'
    val_data_loader = DataLoader(ValData(val_data_dir,val_filename), batch_size=val_batch_size, shuffle=False, num_workers=2)

    # --- Define the network --- #
    net = Transweather()
    
    # --- CHANGE: Calculate and print model parameters ---
    total_params = sum(p.numel() for p in net.parameters())
    trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"Model Parameters | Total: {total_params:,} | Trainable: {trainable_params:,}")

    net = net.to(device)

    # --- Load the network weight --- #
    model_folder = f'./{exp_name}/'
    model_path = os.path.join(model_folder, 'best')
    if not os.path.exists(model_path):
        model_path = os.path.join(model_folder, 'latest')
    
    print(f"Loading model from: {model_path}")
    net.load_state_dict(torch.load(model_path, map_location=device))

    # --- Use the evaluation model in testing --- #
    net.eval()
    category = "my_results"
    os.makedirs(f'./results/{category}/{exp_name}', exist_ok=True)

    # --- Set up psutil to monitor the current process ---
    process = psutil.Process(os.getpid())
    process.cpu_percent(interval=None) # Initialize CPU measurement

    print('--- Testing starts! ---')
    start_time = time.time()
    val_psnr, val_ssim = validation_val(net, val_data_loader, device, exp_name,category, save_tag=True)
    end_time = time.time() - start_time
    
    # --- Get final resource usage and print it ---
    cpu_usage = process.cpu_percent(interval=None)
    ram_usage_gb = process.memory_info().rss / (1024 * 1024 * 1024)

    # --- CHANGE: Get peak GPU memory usage if on MPS device ---
    peak_gpu_mem_gb = 0
    if device.type == 'mps':
        peak_gpu_mem_gb = torch.mps.driver_allocated_memory() / (1024 * 1024 * 1024)

    print("\n--- Performance Stats ---")
    print(f'val_psnr: {val_psnr:.2f}, val_ssim: {val_ssim:.4f}')
    print(f'Validation Time: {end_time:.4f} seconds')
    print(f'CPU Usage: {cpu_usage:.2f}%')
    print(f'RAM Used: {ram_usage_gb:.2f} GB')
    if peak_gpu_mem_gb > 0:
        print(f'Peak GPU Memory Used: {peak_gpu_mem_gb:.2f} GB')