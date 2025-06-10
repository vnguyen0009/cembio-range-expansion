#!/usr/bin/env python3
# -*-coding:utf-8 -*-
'''
@File    :   run_model_predict.py
@Time    :   2025/05/12 13:15:37
@Author  :   Vy Nguyen 
@Desc    :   None
'''
import os, tifffile
import numpy as np

def model_predict(test_train_path, weights_fh):
    global chan_idx, mask_idx
    num_chan = len(chan_idx)
    num_classes = len(mask_idx)
    
    chan_idx2 = [x for x in range(len(mask_idx),len(chan_idx)+2)]
    mask_idx2 = [x for x in range(0,len(mask_idx))]

    model = res.get_resnet18_unet(input_shape = (None,None,num_chan),classes = num_classes,activation = "sigmoid",
                        decoder_filters = (256, 128, 64, 32, 16),
                        encoder_features = ['conv4_block2_out','conv3_block2_out','conv2_block2_out','conv1_relu'],
                        decoder_use_batchnorm = True)

    model.load_weights(weights_fh)
    
    train_fh = os.path.join(test_train_path, 'TRAIN_set_bf_mask.tiff')
    test_fh = os.path.join(test_train_path, 'TEST_set_bf_mask.tiff')
    
    in_train = tifffile.imread(train_fh)
    in_test = tifffile.imread(test_fh)

    train_imgs = in_train[:,:,:,chan_idx2]
    train_masks = in_train[:,:,:,mask_idx2]

    test_imgs = in_test[:,:,:,chan_idx2]
    test_masks = in_test[:,:,:,mask_idx2]

    min_dist = np.min(train_imgs[:,:,:,0])
    max_dist = np.max(train_imgs[:,:,:,0])
    
    norm_train_imgs = norm_input(train_imgs,max_dist, min_dist)
    norm_test_imgs = norm_input(test_imgs,max_dist, min_dist)
    
    y_pred_train = run_batch_model_predict(norm_train_imgs, train_masks, model)
    y_pred_test = run_batch_model_predict(norm_test_imgs, test_masks, model)
    
    out_y_train = os.path.join(test_train_path, 'TRAIN_set_y_pred.tiff')
    out_y_test = os.path.join(test_train_path, 'TEST_set_y_pred.tiff')
    
    tifffile.imwrite(out_y_train, y_pred_train)
    tifffile.imwrite(out_y_test, y_pred_test)
    
