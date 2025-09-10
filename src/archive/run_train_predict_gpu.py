#!/usr/bin/env python3
# -*-coding:utf-8 -*-
'''
@File    :   train_unet_sector_seg.py
@Time    :   2025/05/07 15:13:00
@Author  :   Vy Nguyen 
@Desc    :   None
'''

# Install packages for general use
import os
import re
import argparse

import numpy as np
import tifffile
from matplotlib import pyplot as plt

import tifffile

from sklearn.model_selection import train_test_split

# update enviromental variables
os.environ["SM_FRAMEWORK"] = "tf.keras"
os.environ["XLA_FLAGS"]="--xla_gpu_cuda_data_dir=/home/nguyen.vy4/miniconda3/envs/tf213/lib/"

# Install packages for ML
import tensorflow as tf 
from tensorflow.keras import callbacks
from tensorflow.keras.callbacks import ModelCheckpoint, CSVLogger
from tensorflow.keras import backend as K
import segmentation_models as sm

# only allocate what is needed (using for gpu memory testing)
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    print('found_gpu!:',gpus)
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)

# install custom packages
import make_test_train
import src.archive.train_model as train_model
import myResnetUnetBuilder as res

# define global variables
global seed
global chan_idx
global mask_idx

seed = 5
chan_idx = [2,3,4,5] # index of input channels in 'folder_path'
mask_idx = [0,1] # index of segmentation masks in 'folder_path'

def model_predict(test_train_path, weights_fh):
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
    

def run_train_model(patches_path, batch_size, model_name):
    # Generator functions
    def train_generator():
        for i in range(len(X_train)):
            yield X_train[i], y_train[i]

    def test_generator():
        for i in range(len(X_test)):
            yield X_test[i], y_test[i]
            
    # import data
    img_patches_sub_train = tifffile.imread(os.path.join(patches_path, 'bf_patches_TRAIN.tiff'))
    mask_patches_sub_train = tifffile.imread(os.path.join(patches_path, 'mask_patches_TRAIN.tiff'))

    img_patches_sub_test = tifffile.imread(os.path.join(patches_path, 'bf_patches_TEST.tiff'))
    mask_patches_sub_test = tifffile.imread(os.path.join(patches_path, 'mask_patches_TEST.tiff'))
    
    # Normalize Data
    X_train = train_model.minmax_norm_im_float32(img_patches_sub_train, 65535, 0)
    y_train = mask_patches_sub_train.astype(np.float32) #np.stack((mask_patches_sub_train,)*1, axis=-1)

    print("X_train shape:", X_train.shape)
    print("y_train shape:", y_train.shape)

    X_test = train_model.minmax_norm_im_float32(img_patches_sub_test, 65535, 0)
    y_test = mask_patches_sub_test.astype(np.float32) #np.stack((mask_patches_sub_test,)*1, axis=-1)

    print("X_test shape:", X_test.shape)
    print("y_test shape:", y_test.shape)
    
    # Normalize distance maps for input data
    min_dist = np.min(img_patches_sub_train[:,:,:,0])
    max_dist = np.max(img_patches_sub_train[:,:,:,0])
    
    print(f"Distance values used to normalize distance map: Min: {min_dist}, Max: {max_dist}")

    for ii in range(img_patches_sub_train.shape[0]):
        colony_norm = train_model.minmax_norm_im_float32(img_patches_sub_train[ii,:,:,0], max_dist, min_dist)
        X_train[ii,:,:,0] = colony_norm

    for jj in range(img_patches_sub_test.shape[0]):
        colony_norm = train_model.minmax_norm_im_float32(img_patches_sub_test[jj,:,:,0], max_dist, min_dist)
        X_test[jj,:,:,0] = colony_norm
    
    # Augment data
    train_ds = tf.data.Dataset.from_generator(
        train_generator,
        output_signature=(
            tf.TensorSpec(shape=X_train.shape[1:], dtype=X_train.dtype),
            tf.TensorSpec(shape=y_train.shape[1:], dtype=y_train.dtype)
        )
    )

    test_ds = tf.data.Dataset.from_generator(
        test_generator,
        output_signature=(
            tf.TensorSpec(shape=X_test.shape[1:], dtype=X_test.dtype),
            tf.TensorSpec(shape=y_test.shape[1:], dtype=y_test.dtype)
        )
    )
    train_ds = train_ds.shuffle(len(X_test)//8, reshuffle_each_iteration=True)
    train_ds = train_ds.map(train_model.augment_data, num_parallel_calls=tf.data.experimental.AUTOTUNE)
    train_ds = train_ds.batch(batch_size, drop_remainder=True).prefetch(tf.data.experimental.AUTOTUNE)
    train_ds = train_ds.repeat()

    test_ds = test_ds.shuffle(len(X_test)//8, reshuffle_each_iteration=True)
    test_ds = test_ds.map(train_model.augment_data, num_parallel_calls=tf.data.experimental.AUTOTUNE)
    test_ds = test_ds.batch(batch_size, drop_remainder=True).prefetch(tf.data.experimental.AUTOTUNE)
    train_ds = train_ds.repeat()
    
    # define and compile model
    num_chan = X_train.shape[-1]
    num_classes = y_train.shape[-1]

    model = res.get_resnet18_unet(input_shape = (None,None,num_chan),classes = num_classes,activation = "sigmoid",
                        decoder_filters = (256, 128, 64, 32, 16),
                        encoder_features = ['conv4_block2_out','conv3_block2_out','conv2_block2_out','conv1_relu'],
                        decoder_use_batchnorm = True)

    model.compile(
        optimizer='Adam', 
        loss=bce_jaccard_loss, 
        metrics=[
            iou_score_thresholded,
            f1_score_thresholded,
            precision_thresholded,
            recall_thresholded
        ]
    )
    
    # Create directory for checkpoints if it does not exist
    checkpoint_dir = os.path.join("models/",model_name)

    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)

    csv_logger = CSVLogger(f'{checkpoint_dir}/{model_name}_log.csv', append=True)

    best_checkpoint_path = os.path.join(checkpoint_dir, f"{model_name}_best_weights.hdf5")  # Changed to a fixed filename for best weights
    b_checkpoint_callback = ModelCheckpoint(
        filepath=best_checkpoint_path,
        save_best_only=True,
        #monitor='val_iou_score',
        monitor='val_iou_score_thresholded',
        mode='max'
    )

    last_checkpoint_path = os.path.join(checkpoint_dir, f"{model_name}_last_weights.hdf5")  # Changed to a fixed filename for best weights
    l_checkpoint_callback = ModelCheckpoint(
        filepath=last_checkpoint_path,
        save_best_only=False,
        #monitor='val_loss',
        #mode='min'
    )

    # callback for early stopping

    earlystopping = callbacks.EarlyStopping(monitor="val_iou_score_thresholded",
                                            #monitor='val_iou_score',
                                            mode="max",
                                            patience=5,
                                            restore_best_weights=True)


    cb = [csv_logger, b_checkpoint_callback,l_checkpoint_callback, earlystopping]

    history = model.fit(
        train_ds,
        validation_data=test_ds,
        steps_per_epoch=len(X_train) // batch_size,
        validation_steps=len(X_test) // batch_size,
        epochs=25,
        callbacks=cb
    )
    
    # clean-up
    del X_train, y_train, X_test, y_test, train_ds, test_ds

def create_test_train_patches(folder_path, patches_path, test_train_path):
    # test train split
    file_list = os.listdir(folder_path)
    file_list = [f for f in file_list if '.tif' in f.lower()]

    fh_train, fh_test = train_test_split(file_list, test_size = 0.20, random_state = seed)

    print(f"Number of training samples: {len(fh_train)}\nNumber of test samples: {len(fh_test)}")
    
    # Create image and mask stacks
    X_train, y_train = make_test_train.make_img_and_mask_stacks(folder_path, fh_train, chan_idx=chan_idx, mask_idx=mask_idx)
    X_test, y_test = make_test_train.make_img_and_mask_stacks(folder_path, fh_test, chan_idx=chan_idx, mask_idx=mask_idx)

    print(f"Input Training data shape: {X_train.shape}")
    print(f"Actual Prediction Training data shape: {y_train.shape}")
    
    # replace colony mask with distance map where each pixel contains the distance between that pixel and the edge of the colony
    for ii in range(X_train.shape[0]):
        dist_map, boundaries = make_test_train.create_colony_interior_distance_map(X_train[ii,:,:,0])
        X_train[ii, :, :, 0] = dist_map

    for jj in range(X_test.shape[0]): 
        dist_map, boundaries = make_test_train.create_colony_interior_distance_map(X_test[jj,:,:,0])
        X_test[jj, :, :, 0] = dist_map
        
    # Patchify and output training data
    os.makedirs(patches_path, exist_ok=True)

    img_train_file = os.path.join(patches_path, 'bf_patches_TRAIN.tiff')
    mask_train_file = os.path.join(patches_path, 'mask_patches_TRAIN.tiff')

    make_test_train.patches_in_batches(X_train, y_train, 
                    py=256, px=256,
                    sy=128,sx=128, 
                    frac=0.01, 
                    prob=0.2,
                    img_output_file=img_train_file, 
                    mask_output_file=mask_train_file
                    )
    
    # Patchify and output test data
    img_test_file = os.path.join(patches_path, 'bf_patches_TEST.tiff')
    mask_test_file = os.path.join(patches_path, 'mask_patches_TEST.tiff')

    make_test_train.patches_in_batches(X_test, y_test, 
                    py=256, px=256,
                    sy=128,sx=128, 
                    frac=0.01, 
                    prob=0.2, 
                    img_output_file=img_test_file, 
                    mask_output_file=mask_test_file
                    )
    
    """ save the test data without patchify for later eval on full images"""
    os.makedirs(test_train_path, exist_ok=True)

    train_bf_mask = np.concatenate((y_train,X_train),axis =3)#.astype(np.uint16)
    test_bf_mask = np.concatenate((y_test,X_test),axis =3)#.astype(np.uint16)

    tifffile.imwrite(os.path.join(test_train_path, 'TRAIN_set_bf_mask.tiff'),train_bf_mask)
    tifffile.imwrite(os.path.join(test_train_path, 'TEST_set_bf_mask.tiff'),test_bf_mask)
    
    # clean-up
    del X_train, y_train, X_test, y_test, train_bf_mask, test_bf_mask

def norm_input(imgs,max_dist, min_dist):
    norm_imgs = train_model.minmax_norm_im_float32(imgs, 65535, 0)
    
    for ii in range(imgs.shape[0]):
        colony_norm = train_model.minmax_norm_im_float32(imgs[ii,:,:,0], max_dist, min_dist)
        norm_imgs[ii,:,:,0] = colony_norm
    
    return(norm_imgs)
        
def run_batch_model_predict(in_imgs, in_masks, model):
    num_imgs = in_imgs.shape[0]
    
    out_img = np.zeros(in_masks.shape)

    for ii in range(0,num_imgs):
        img = in_imgs[ii]
        mask = in_masks[ii]
        
        crop_img = make_test_train.crop_image_center(img, (img.shape[1]//32)*32, (img.shape[0]//32)*32)
        crop_img = np.expand_dims(crop_img, axis=0)
        
        predict_img = model.predict(crop_img)

        # export results
        result = np.squeeze(predict_img)
        result_mask = np.zeros(result.shape, dtype=np.uint16)
        result_mask[result > 0.5] = 1
        
        out_img[ii] = result_mask
        
    return(out_img)

def f1_score_thresholded(y_true, y_pred, threshold=0.5):
    y_pred = tf.cast(y_pred > threshold, tf.float32)  # Apply threshold

    tp = K.sum(y_true * y_pred)
    fp = K.sum(y_pred) - tp
    fn = K.sum(y_true) - tp

    f1 = (2 * tp) / (2 * tp + fp + fn + K.epsilon())  # Avoid division by zero
    return f1

def precision_thresholded(y_true, y_pred, threshold=0.5):
    y_pred = tf.cast(y_pred > threshold, tf.float32)

    tp = K.sum(y_true * y_pred)
    fp = K.sum(y_pred) - tp

    precision = tp / (tp + fp + K.epsilon())  # Avoid division by zero
    return precision

def recall_thresholded(y_true, y_pred, threshold=0.5):
    y_pred = tf.cast(y_pred > threshold, tf.float32)

    tp = K.sum(y_true * y_pred)
    fn = K.sum(y_true) - tp

    recall = tp / (tp + fn + K.epsilon())  # Avoid division by zero
    return recall

def iou_score_thresholded(y_true, y_pred, threshold=0.5):
    y_pred = tf.cast(y_pred > threshold, tf.float32)

    intersection = K.sum(y_true * y_pred)
    union = K.sum(y_true) + K.sum(y_pred) - intersection

    return (intersection + K.epsilon()) / (union + K.epsilon())

def jaccard_loss(y_true, y_pred, smooth=1e-6, threshold=0.5):
    """
    Compute Jaccard loss (1 - IoU) with thresholded predictions.
    """
    y_pred = tf.cast(y_pred > threshold, tf.float32)  # Apply threshold

    intersection = K.sum(y_true * y_pred, axis=[1,2,3])  # Sum over spatial dimensions
    union = K.sum(y_true, axis=[1,2,3]) + K.sum(y_pred, axis=[1,2,3]) - intersection

    jaccard = (intersection + smooth) / (union + smooth)
    return 1 - K.mean(jaccard)  # Mean over batch

def bce_jaccard_loss(y_true, y_pred, alpha=0.5, threshold=0.5):
    """
    Combined Binary Cross-Entropy (BCE) and Jaccard loss.
    """
    # Binary Cross-Entropy loss
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)

    # Jaccard loss
    jaccard = jaccard_loss(y_true, y_pred, threshold=threshold)

    # Weighted combination of both losses
    return alpha * bce + (1 - alpha) * jaccard

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Script that processes training and test data and trains model"
    )
    parser.add_argument("--in_dir", required=True, type=str)
    parser.add_argument("--model_name", required=True, type=str)
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    folder_path = args.in_dir
    model_name = args.model_name
    batch_size = args.batch_size
    
    base_dir, _ = os.path.split(folder_path)
    train_dat_dir = os.path.join(base_dir, 'training_data')
    test_train_path = os.path.join(train_dat_dir, 'test_train')
    patches_path = os.path.join(train_dat_dir, 'patches')
    checkpoint_dir = os.path.join("models/",model_name)
    best_checkpoint_path = os.path.join(checkpoint_dir, f"{model_name}_best_weights.hdf5")
    
    print(f"Processing test and training data...")
    create_test_train_patches(folder_path, patches_path, test_train_path)
    
    print(f"Training model {model_name}...")
    run_train_model(patches_path, batch_size, model_name)
    
    print(f"Running model predict...")
    model_predict(test_train_path, best_checkpoint_path)
    