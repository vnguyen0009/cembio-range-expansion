#!/usr/bin/env python3
# -*-coding:utf-8 -*-
'''
@File    :   make_test_train.py
@Time    :   2024/04/23 16:27:00
@Author  :   Vy Nguyen 
@Desc    :   None
'''
import os
import tifffile
import numpy as np
import cv2
from skimage import measure
import tensorflow as tf
from matplotlib import pyplot as plt
from tqdm import tqdm

def create_colony_interior_distance_map(binary_image):
    """
    Creates a distance map from a binary image of a colony, where each pixel value 
    represents the distance to the nearest colony boundary, but only for pixels inside the colony.
    
    Parameters:
    -----------
    binary_image : numpy.ndarray
        Binary image where the colony is represented by 1s and background by 0s
        
    Returns:
    --------
    distance_map : numpy.ndarray
        Array where each pixel value is the distance from that pixel to the nearest colony boundary
        (only inside the colony, outside pixels are set to 0)
    boundaries : numpy.ndarray
        Binary image highlighting the colony boundaries
    """
    # Ensure input is binary
    binary = (binary_image > 0).astype(np.uint8)
    
    # Extract the boundaries of the colony
    # Apply morphological operations to get the boundary
    kernel = np.ones((3, 3), np.uint8)
    eroded = cv2.erode(binary, kernel, iterations=1)
    boundaries = binary - eroded
    
    # Calculate distance transform (only inside the colony)
    # Pixels inside get positive values, outside pixels are 0
    dist_inside = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    
    return dist_inside, boundaries

# Crop image to correct input shape
def crop_image_center(img, target_width, target_height):
    # Calculate the center and the cropping box
    center_x, center_y = img.shape[1] // 2, img.shape[0] // 2
    half_width, half_height = target_width // 2, target_height // 2

    # Define the slicing indices
    start_x = max(center_x - half_width, 0)
    end_x = min(center_x + half_width, img.shape[1])
    start_y = max(center_y - half_height, 0)
    end_y = min(center_y + half_height, img.shape[0])

    # Crop the image using slicing
    img_cropped = img[start_y:end_y, start_x:end_x]

    return(img_cropped)
    
# Process samples
def make_img_and_mask_stacks(folder_path,file_list, chan_idx, mask_idx):
    target_height = 132 * 32
    target_width = 140 * 32
    
    # initialize super stack
    test_image = tifffile.imread(os.path.join(folder_path, file_list[0]))

    test_BF_down = test_image[chan_idx]
    #test_mask_down = test_image[0]
    
    X = np.empty((len(file_list), len(chan_idx), target_height, target_width), dtype=np.float32)
    y = np.empty((len(file_list), len(mask_idx), target_height, target_width), dtype=np.float32)

    # read in data
    for i, file_name in enumerate(file_list):
        # read in image
        file_path = os.path.join(folder_path, file_name)
        image = tifffile.imread(file_path)
        #print(image.shape)
        image = np.array([crop_image_center(i,target_width=target_width, target_height=target_height) for i in image])
        # normalize image
        #img_norm = center_norm_im_float32(image[chan_idx])
        mask = image[mask_idx]
        
        # append to super stacks
        #X[i] = img_norm
        X[i] = image[chan_idx]
        y[i] = mask
        
    # reshape training data to get (sample_num, y, x, num_channels)
    X = X.transpose(0,2,3,1)
    y = y.transpose(0,2,3,1)
    return(X,y)

# patchify and export data
# https://chatgpt.com/share/6792a4c4-bfbc-8000-bb36-d9b10e38e2fc
def create_presence_array(image):
    """
    Create an array where each location has a 1 if there is anything in any channel of the image.
    
    Parameters:
    - image (numpy.ndarray): A 3D array representing the image, where the last dimension corresponds to channels.
    
    Returns:
    - numpy.ndarray: A 2D binary array where 1 indicates the presence of non-zero values in any channel.
    """
    # Check if the image has more than one channel
    if len(image.shape) == 3:
        # Sum along the channel axis and set presence to 1 if any value is non-zero
        presence_array = np.any(image > 0, axis=-1).astype(int)
    elif len(image.shape) == 2:
        # For single-channel images, directly check for non-zero values
        presence_array = (image > 0).astype(int)
    else:
        raise ValueError("Input image must be a 2D or 3D array.")
    
    return presence_array

def check_mask_exclude_neg(mask, frac, prob):
    check_mask = create_presence_array(mask)
    
    if np.sum(check_mask) > check_mask.shape[0] * check_mask.shape[1] * frac:
        return 1
    elif np.random.uniform(0,1) < prob:
        return 1
    else:
        return 0
'''    
def patches_in_batches(X_data, y_data, py, px, sy, sx, frac, prob, img_output_file, mask_output_file, batch_size=1):
    num_batches = len(X_data) // batch_size
    num_chans = X_data.shape[3]
    num_masks = y_data.shape[3]
    
    # Initialize counters and first-time flag
    total_patches = 0
    first_write = True
    
    for i in range(num_batches):
        batch_X = X_data[i * batch_size : (i+1) * batch_size]
        batch_y = y_data[i * batch_size : (i+1) * batch_size]
        
        im_patches_X_batch = tf.image.extract_patches(images=batch_X,
                               sizes=[1, py, px, 1],
                               strides=[1, sy, sx, 1],
                               rates=[1, 1, 1, 1],
                               padding='VALID')
        
        mask_patches_y_batch = tf.image.extract_patches(images=batch_y,
                               sizes=[1, py, px, 1],
                               strides=[1, sy, sx, 1],
                               rates=[1, 1, 1, 1],
                               padding='VALID')
        mask_patches_reshaped = np.array(tf.reshape(mask_patches_y_batch, [-1, py, px, num_masks]))
        im_patches_reshaped = np.array(tf.reshape(im_patches_X_batch, [-1, py, px, num_chans]))
        
        accepted_masks = [check_mask_exclude_neg(m, frac, prob) for m in mask_patches_reshaped]
        
        mask_patches_sub = np.array([m for i, m in enumerate(mask_patches_reshaped) if accepted_masks[i] == 1])
        img_patches_sub = np.array([m for i, m in enumerate(im_patches_reshaped) if accepted_masks[i] == 1])
        num_patches = img_patches_sub.shape[0]
        num_mask_patches = mask_patches_sub.shape[0]

        # Save patches incrementally
        if first_write:
            append_boo = False
            first_write = False
            
            # Save sample patches for visualization
            if img_patches_sub.shape[0] > 0:
                sample_img_patches = img_patches_sub[:min(5, img_patches_sub.shape[0])]
                sample_mask_patches = mask_patches_sub[:min(5, mask_patches_sub.shape[0])]
        else:
            append_boo = True
        
        # Write out tifs
        with tifffile.TiffWriter(img_output_file, append=append_boo, bigtiff=True, imagej=False) as tif:
            for ii in range(0,num_patches):
                #print(img_patches_sub[ii, ...].shape)
                tif.write(img_patches_sub[ii, ...], 
                        metadata={'axes':'YXC'},
                        photometric='minisblack',
                        contiguous=False)

        with tifffile.TiffWriter(mask_output_file, append=append_boo, bigtiff=True, imagej=False) as tif:
            for ii in range(0,num_mask_patches):
                tif.write(mask_patches_sub[ii, ...], 
                        metadata={'axes':'YXC'},
                        photometric='minisblack',
                        contiguous=False)
                
        # Update counter
        total_patches += img_patches_sub.shape[0]
        
        # Memory cleanup
        del batch_X, batch_y, im_patches_X_batch, mask_patches_y_batch
        del mask_patches_reshaped, im_patches_reshaped, accepted_masks
        del mask_patches_sub, img_patches_sub
        
        # Print progress
        print(f"Batch {i+1}/{num_batches} processed, total patches: {total_patches}")
    
    print(f"Total patches saved: {total_patches}")
    
    # Visualization with sample patches
    if 'sample_img_patches' in locals():
        fig, axs = plt.subplots(1, min(5, sample_img_patches.shape[0]), figsize=(20, 5))
        for i in range(min(5, sample_img_patches.shape[0])):
            axs[i].imshow(sample_img_patches[i,:,:,0], cmap='gray')
            axs[i].imshow(sample_mask_patches[i,:,:,0], cmap='Reds', alpha=0.3)
        plt.show()
'''
def patches_in_batches(X_data, y_data, py, px, sy, sx, frac, prob, img_output_file, mask_output_file, batch_size=1):
    num_batches = len(X_data) // batch_size
    
    num_chans = X_data.shape[3]
    num_masks = y_data.shape[3]
    
    all_img_patches = []
    all_mask_patches = []
 
    for i in tqdm(range(num_batches)):
        batch_X = X_data[i * batch_size : (i+1) * batch_size]
        batch_y = y_data[i * batch_size : (i+1) * batch_size]
        
        im_patches_X_batch = tf.image.extract_patches(images=batch_X,
                               sizes=[1, py, px, 1],
                               strides=[1,sy, sx, 1],
                               rates=[1, 1, 1, 1],
                               padding='VALID')
 
        mask_patches_y_batch = tf.image.extract_patches(images=batch_y,
                               sizes=[1, py, px, 1],
                               strides=[1,sy, sx, 1],
                               rates=[1, 1, 1, 1],
                               padding='VALID')
        
        mask_patches_reshaped = np.array(tf.reshape(mask_patches_y_batch, [-1, py, px, num_masks]))
        im_patches_reshaped = np.array(tf.reshape(im_patches_X_batch, [-1, py, px, num_chans]))
        #print(mask_patches_reshaped[0].shape)
        
        accepted_masks = [check_mask_exclude_neg(m, frac, prob) for m in mask_patches_reshaped]
        
        mask_patches_sub = np.array([m for i, m in enumerate(mask_patches_reshaped) if accepted_masks[i] == 1])
        img_patches_sub = np.array([m for i, m in enumerate(im_patches_reshaped) if accepted_masks[i] == 1])
        
        all_img_patches.extend(img_patches_sub) 
        all_mask_patches.extend(mask_patches_sub)
        
        # Memory cleanup
        del batch_X, batch_y, im_patches_X_batch, mask_patches_y_batch, mask_patches_reshaped, im_patches_reshaped, accepted_masks, mask_patches_sub, img_patches_sub
         
    # Concatenate all the selected patches
    #final_img_patches = np.concatenate(all_img_patches, axis=0)
    #final_mask_patches = np.concatenate(all_mask_patches, axis=0)
    all_img_patches = np.array(all_img_patches)
    all_mask_patches = np.array(all_mask_patches)

    print(f"Input image patches shape: {all_img_patches.shape}")
    print(f"Output mask patches shape: {all_mask_patches.shape}")
    
    fig, axs = plt.subplots(1, 5, figsize=(20, 5))
    for i in range(5):
        ri = np.random.randint(0, all_img_patches.shape[0])  # Updated to dynamically determine the maximum index
        axs[i].imshow(all_img_patches[ri,:,:,0], cmap='gray')
        axs[i].imshow(all_mask_patches[ri,:,:,0], cmap='Reds', alpha=0.3)
    plt.show()
    
    # saving
    tifffile.imwrite(img_output_file, all_img_patches, bigtiff=True)
    tifffile.imwrite(mask_output_file, all_mask_patches, bigtiff=True)
