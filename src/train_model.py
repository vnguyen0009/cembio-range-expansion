#!/usr/bin/env python3
# -*-coding:utf-8 -*-
'''
@File    :   train_model.py
@Time    :   2024/5/01 20:32:00
@Author  :   Vy Nguyen 
@Desc    :   None
'''
import numpy as np
import tensorflow as tf 
from tensorflow.keras import backend as K

# Performance functions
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

# Normalize Data
# https://chatgpt.com/share/67940723-5614-8000-9e14-c4843beda0db
def center_norm_im_float32(images):
    """
    Normalize a batch of images per channel.

    Args:
        images (numpy.ndarray): A 4D array of shape (number_of_samples, y, x, channel).
    
    Returns:
        numpy.ndarray: Normalized images with the same shape as input.
    """
    images_float = images.astype(np.float32)
    
    # Calculate mean and std per channel across all samples and spatial dimensions
    mean = np.mean(images_float, axis=(0, 1, 2), keepdims=True)  # Shape: (sample, y, x, channel)
    std = np.std(images_float, axis=(0, 1, 2), keepdims=True)    # Shape: (sample, y, x, channel)
    
    # Normalize each channel independently
    normalized_stack = (images_float - mean) / std
    
    return normalized_stack
    
def minmax_norm_im_float32(images, img_max, img_min):
    images_float = images.astype(np.float32)
    
    # Normalize each channel independently
    normalized_stack = (images_float - img_min) / (img_max-img_min)
    
    return normalized_stack
'''
def minmax_norm_im_float32(images):
    """
    Normalize a batch of images per channel.

    Args:
        images (numpy.ndarray): A 4D array of shape (number_of_samples, y, x, channel).
    
    Returns:
        numpy.ndarray: Normalized images with the same shape as input.
    """
    images_float = images.astype(np.float32)
    
    # Calculate mean and std per channel across all samples and spatial dimensions
    img_max = np.max(images_float, axis=(0, 1, 2), keepdims=True)  # Shape: (sample, y, x, channel)
    img_min = np.min(images_float, axis=(0, 1, 2), keepdims=True)    # Shape: (sample, y, x, channel)
    
    # Normalize each channel independently
    normalized_stack = (images_float - img_min) / (img_max-img_min)
    
    return normalized_stack
'''
# Augment training data
def augment_data(image, mask):
    # Ensure the same random flip is applied to both image and mask
    flip_lr = tf.random.uniform([], 0, 1) < 0.5
    flip_ud = tf.random.uniform([], 0, 1) < 0.5

    if flip_lr:
        image = tf.image.flip_left_right(image)
        mask = tf.image.flip_left_right(mask)

    if flip_ud:
        image = tf.image.flip_up_down(image)
        mask = tf.image.flip_up_down(mask)
    '''
    # Brightness and contrast augmentation only for the image
    if tf.random.uniform([], 0, 1) < 0.5:  # Apply brightness adjustment with a 50% chance
        contrast_factor = tf.random.uniform([], 0.8, 1.2)
        image = image * contrast_factor

    if tf.random.uniform([], 0, 1) < 0.5:  # Apply contrast adjustment with a 50% chance
        brightness_factor = tf.random.uniform([], -0.2, 0.2)
        #mean = tf.reduce_mean(image)
        image = image+brightness_factor#(image - mean) * contrast_factor + mean
    '''
    return image, mask

