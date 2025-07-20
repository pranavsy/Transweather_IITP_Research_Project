import time
import torch
import argparse
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from train_data_functions import TrainData
from val_data_functions import ValData
from utils import to_psnr, print_log, validation
from torchvision.models import vgg16, VGG16_Weights # --- CHANGE: Added VGG16_Weights for new API
from perceptual import LossNetwork
import os
import numpy as np
import random
from transweather_model import Transweather

plt.switch_backend('agg')

# --- CHANGE: Wrapped the entire script in `if __name__ == '__main__':`
# This is crucial for multiprocessing to work correctly on macOS.
if __name__ == '__main__':
    # --- Parse hyper-parameters --- #
    parser = argparse.ArgumentParser(description='Hyper-parameters for network')
    parser.add_argument('-learning_rate', help='Set the learning rate', default=2e-4, type=float)
    parser.add_argument('-crop_size', help='Set the crop_size', default=[256, 256], nargs='+', type=int)
    parser.add_argument('-train_batch_size', help='Set the training batch size', default=18, type=int)
    parser.add_argument('-epoch_start', help='Starting epoch number of the training', default=0, type=int)
    parser.add_argument('-lambda_loss', help='Set the lambda in loss function', default=0.04, type=float)
    parser.add_argument('-val_batch_size', help='Set the validation/test batch size', default=1, type=int)
    parser.add_argument('-exp_name', help='directory for saving the networks of the experiment', type=str)
    parser.add_argument('-seed', help='set random seed', default=19, type=int)
    parser.add_argument('-num_epochs', help='number of epochs', default=200, type=int)
    args = parser.parse_args()

    learning_rate = args.learning_rate
    crop_size = args.crop_size
    train_batch_size = args.train_batch_size
    epoch_start = args.epoch_start
    lambda_loss = args.lambda_loss
    val_batch_size = args.val_batch_size
    exp_name = args.exp_name
    num_epochs = args.num_epochs

    # --- Set random seed --- #
    seed = args.seed
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)
        random.seed(seed)
        print(f'Seed: {seed}')

    print('--- Hyper-parameters for training ---')
    print(f'learning_rate: {learning_rate}\ncrop_size: {crop_size}\ntrain_batch_size: {train_batch_size}\nval_batch_size: {val_batch_size}\nlambda_loss: {lambda_loss}')

    # --- Set up data directories --- #
    train_data_dir = './data/train/'
    val_data_dir = './data/test/'

    # --- CHANGE: Set up device for Mac (MPS) ---
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # --- Define the network and move it to the correct device ---
    net = Transweather()
    net = net.to(device)

    # --- Build optimizer --- #
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)

    # --- Define the perceptual loss network --- #
    # --- CHANGE: Using new `weights` argument to avoid warnings ---
    vgg_model = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:16]
    vgg_model = vgg_model.to(device)
    for param in vgg_model.parameters():
        param.requires_grad = False

    # --- Load the network weight --- #
    # --- CHANGE: Using os.makedirs for robust directory creation ---
    weights_dir = f'./{exp_name}/'
    os.makedirs(weights_dir, exist_ok=True)
    try:
        # --- CHANGE: Added map_location for safely loading model ---
        net.load_state_dict(torch.load(os.path.join(weights_dir, 'best'), map_location=device))
        print('--- weight loaded ---')
    except:
        print('--- no weight loaded ---')

    loss_network = LossNetwork(vgg_model)
    loss_network.eval()

    # --- Data Loaders --- #
    # --- CHANGE: Pointing to the ACDC dataset .txt files ---
    labeled_name = 'allweather.txt'
    val_filename1 = 'raindroptesta.txt'

    # --- CHANGE: Reduced num_workers to a safer value for macOS ---
    lbl_train_data_loader = DataLoader(TrainData(crop_size, train_data_dir, labeled_name), batch_size=train_batch_size, shuffle=True, num_workers=8)
    val_data_loader1 = DataLoader(ValData(val_data_dir, val_filename1), batch_size=val_batch_size, shuffle=False, num_workers=8)

    # --- Initial validation --- #
    net.eval()
    old_val_psnr1, old_val_ssim1 = validation(net, val_data_loader1, device, exp_name)
    print(f'Initial Val_PSNR: {old_val_psnr1:.2f}, Initial Val_SSIM: {old_val_ssim1:.4f}')

    net.train()
    for epoch in range(epoch_start, num_epochs):
        psnr_list = []
        start_time = time.time()
        # --- CHANGE: Disabled the old/buggy learning rate scheduler ---
        # adjust_learning_rate(optimizer, epoch)

        for batch_id, train_data in enumerate(lbl_train_data_loader):
            input_image, gt, imgid = train_data
            input_image = input_image.to(device)
            gt = gt.to(device)

            optimizer.zero_grad()
            net.train()
            pred_image = net(input_image)

            smooth_loss = F.smooth_l1_loss(pred_image, gt)
            perceptual_loss = loss_network(pred_image, gt)
            loss = smooth_loss + lambda_loss * perceptual_loss

            loss.backward()
            optimizer.step()

            psnr_list.extend(to_psnr(pred_image, gt))
            if not batch_id % 100:
                print(f'Epoch: {epoch}, Iteration: {batch_id}')

        train_psnr = sum(psnr_list) / len(psnr_list)

        # --- Validation and logging --- #
        net.eval()
        val_psnr1, val_ssim1 = validation(net, val_data_loader1, device, exp_name)
        one_epoch_time = time.time() - start_time
        print_log(epoch + 1, num_epochs, one_epoch_time, train_psnr, val_psnr1, val_ssim1, exp_name)

        # --- Save model checkpoints --- #
        torch.save(net.state_dict(), os.path.join(weights_dir, 'latest'))
        if val_psnr1 >= old_val_psnr1:
            torch.save(net.state_dict(), os.path.join(weights_dir, 'best'))
            print('model saved')
            old_val_psnr1 = val_psnr1