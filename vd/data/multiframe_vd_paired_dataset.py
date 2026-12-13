import torch
from torch.utils import data as data

from vd.data.data_util import *
from basicsr.data.transforms import augment, paired_random_crop
from basicsr.utils import FileClient, imfrombytes, img2tensor
from basicsr.utils.registry import DATASET_REGISTRY

import numpy as np


def ensure_rgb(image):
    if isinstance(image, np.ndarray):
        if image.shape[2] == 4:  # RGBA
            return image[:, :, :3]  # 转换为RGB
        elif image.shape[2] == 1:  # 灰度
            return np.repeat(image, 3, axis=2)
    return image

@DATASET_REGISTRY.register()
class MultiFrameVDPairedImageDataset(data.Dataset):
    def __init__(self, opt):
        super(MultiFrameVDPairedImageDataset, self).__init__()
        self.opt = opt
        # file client (io backend)
        self.file_client = None
        self.io_backend_opt = opt['io_backend']

        self.gt_folder, self.lq_folder = opt['dataroot_gt'], opt['dataroot_lq']

        if self.opt['phase'] == 'train':
            self.paths = multiframe_paired_paths_from_folders_train([self.lq_folder, self.gt_folder])
        else:
            self.paths = multiframe_paired_paths_from_folders_val([self.lq_folder, self.gt_folder])

    def __getitem__(self, index):
        if self.file_client is None:
            self.file_client = FileClient(self.io_backend_opt.pop('type'), **self.io_backend_opt)

        key = self.paths[index]['key']

        # Load gt image and alignratio.
        gt_path = self.paths[index]['gt_path']
        img_gt = read_img(gt_path)

        # Load lq images.
        lq_0_path = self.paths[index]['lq_0_path']
        img_lq_0 = read_img(lq_0_path)

        lq_1_path = self.paths[index]['lq_1_path']
        img_lq_1 = read_img(lq_1_path)

        lq_2_path = self.paths[index]['lq_2_path']
        img_lq_2 = read_img(lq_2_path)
        # print('46:index,img_lq_0.shape:',index,img_lq_0.shape,'img_lq_1.shape:',img_lq_1.shape,'img_lq_2.shape:',img_lq_2.shape)
        # augmentation for training
        if self.opt['phase'] == 'train':
            img_gt, img_lq_0, img_lq_1, img_lq_2 = augment([img_gt, img_lq_0, img_lq_1, img_lq_2], self.opt['use_hflip'], self.opt['use_rot'])


        img_gt = ensure_rgb(img_gt)
        img_lq_0 = ensure_rgb(img_lq_0)
        img_lq_1 = ensure_rgb(img_lq_1)
        img_lq_2 = ensure_rgb(img_lq_2)
        # BGR to RGB, HWC to CHW, numpy to tensor
        img_gt, img_lq_0, img_lq_1, img_lq_2 = img2tensor([img_gt, img_lq_0, img_lq_1, img_lq_2], bgr2rgb=True, float32=True)

        img_lqs = torch.stack((img_lq_0, img_lq_1, img_lq_2), dim=0)

        return {'lq': img_lqs, 'gt': img_gt, 'key': key}

    def __len__(self):
        return len(self.paths)