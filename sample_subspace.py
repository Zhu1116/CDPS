import argparse
import os

import numpy as np
import torch as th

import scipy.io as sio

import torch.cuda

from diffusion.fcn import FCN as spe_net
from diffusion.diffusion_subspace import GaussianDiffusion
from diffusion.unet import UNetModel
from utils.evaluation import MetricsCal

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def load_data(data_dir, data_type):
    data_name = data_type + '.mat'
    data_path = os.path.join(data_dir, data_name)
    mat = sio.loadmat(data_path)

    HRHSI = mat['HRHSI']
    HRMSI = mat['HRMSI']
    LRHSI = mat['LRHSI']

    HRMSI_tensor = th.from_numpy(np.float32(HRMSI)).permute(2, 0, 1).unsqueeze(0)
    LRHSI_tensor = th.from_numpy(np.float32(LRHSI)).permute(2, 0, 1).unsqueeze(0)

    return HRHSI, {'LRHSI': LRHSI_tensor.to(device), 'HRMSI': HRMSI_tensor.to(device)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    data_type = 'cave'  # cave, pavia, wdc

    parser.add_argument('--data_type', type=str, default=data_type)
    parser.add_argument('--data_dir', type=str, default='data/'+data_type)
    parser.add_argument('--result_dir', type=str, default='result/'+data_type+'/output')
    parser.add_argument('--ckpt_spa', type=str, default='ckpt/'+data_type+'/spa.pt')
    parser.add_argument('--ckpt_spe', type=str, default='ckpt/'+data_type+'/spe.pt')

    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--rank', type=int, default=8)
    parser.add_argument('--scale', type=int, default=4)
    parser.add_argument('--num_steps', type=int, default=1000)
    parser.add_argument('--beta_schedule', type=str, default='exp')

    args = parser.parse_args()
    args = vars(args)

    os.makedirs(args['result_dir'], exist_ok=True)
    if not os.path.exists(os.path.join(args['result_dir'], 'x')):
        os.mkdir(os.path.join(args['result_dir'], 'x'))

    device = 'cpu' if int(args['gpu']) < 0 else 'cuda:'+args['gpu']

    # initialize networks
    Net_spa = []
    Net_spe = []
    rank = args['rank']
    for i in range(rank):
        spa = UNetModel(
            image_size=256,
            in_channels=1,
            model_channels=64,
            out_channels=1,
            num_res_blocks=1,
            attention_resolutions=tuple([8]),
            channel_mult=(1, 2),
            num_heads=1,
            use_scale_shift_norm=True
        )
        spa = spa.to(device)
        spa.load_state_dict(torch.load(args['ckpt_spa']))
        Net_spa.append(spa)

        if data_type == 'cave':
            spe = spe_net(    # cave
                ch_in=31, ch_out=31,
                num_hidden=[128, 256, 128],
                time_embedding_dim=20,
                num_embeddings=args['num_steps']
            )
        elif data_type == 'pavia':
            spe = spe_net(  # pavia
                ch_in=103, ch_out=103,
                num_hidden=[256, 512, 256],
                time_embedding_dim=60,
                num_embeddings=args['num_steps']
            )
        elif data_type == 'wdc':
            spe = spe_net(  # wdc
                ch_in=191, ch_out=191,
                num_hidden=[400, 800, 400],
                time_embedding_dim=100,
                num_embeddings=args['num_steps']
            )
        spe = spe.to(device)
        spe.load_state_dict(torch.load(args['ckpt_spe']))
        Net_spe.append(spe)
    nets = [Net_spa, Net_spe]

    # diffusion model
    diffusion = GaussianDiffusion(
        nets,
        timesteps=args['num_steps'],
        beta_schedule=args['beta_schedule'],
        args=args
    )
    diffusion = diffusion.to(device)

    # load data
    HRHSI, y = load_data(args['data_dir'], data_type)
    H, W, C = HRHSI.shape

    # initialize input(noise)
    spa_img = torch.randn([1, rank, H, W], device=device)
    spe_img = torch.randn([1, rank, C], device=device)

    # sample
    out = diffusion.sample_subspace(x=[spa_img, spe_img], y=y)

    # evaluate
    recon = out['img']
    rmse, psnr, sam, ergas, ssim, uiqi = MetricsCal(HRHSI, recon, 4)
    print('rmse: ', rmse)
    print('psnr: ', psnr)
    print('sam:  ', sam)
    print('ergas:', ergas)
    print('ssim: ', ssim)
    print('uiqi: ', uiqi)

    # save
    sio.savemat(args['result_dir']+'/recon_info.mat',
                {
                    'rmse': rmse,
                    'psnr': psnr,
                    'sam': sam,
                    'ergas': ergas,
                    'ssim': ssim,
                    'uiqi': uiqi,
                    'distance': out['distance'],
                    'HRHSI': HRHSI,
                    'recon': recon,
                    'A': out['spa'],
                    'E': out['spe']
                })
