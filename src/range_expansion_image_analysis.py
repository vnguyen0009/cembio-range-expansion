#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr  6 02:05:36 2023

@author: vynguyen
"""

import numpy as np
import cv2
from skimage import exposure, io, util
import matplotlib.pyplot as plt
from numpy import ma

class range_expansion:
    def __init__(self, combo, rep, time):
        self.imgs = {}
        self.combo = combo
        self.time = time
        self.rep = rep
        self.ksize = [9, 9]

    def read_channel(self, chan_name, path, plot=False, bright_field=False):
        img = cv2.imread(rf"{path}", cv2.IMREAD_GRAYSCALE)

        down = cv2.pyrDown(img)

        self.imgs[chan_name] = down

        if bright_field==True:
            if  hasattr(self, 'BF_key'):
                print(f'Bright Field channel already chosen as {self.BF_key}')
                return
            else:
                self.BF_key = chan_name

        if plot == True:
            io.imshow(down)
            plt.show()
            plt.close()

    def display_channel(self, chan_name):
        io.imshow(self.imgs[chan_name])
        plt.show()
        plt.close()
    
    def adapt_thresh(self,  chan_name):
        img = imgs[chan_name]
        
        thresh  = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 199, 5)


    def colony_center(self, chan_keys, plot=False):
        chan_list = []
        # Go through each channel, process using area inside foreground mask
        for chan in chan_keys:
            
            if chan == self.BF_key:
                chan_img = util.invert(self.imgs[chan])
            else:
                chan_img = self.imgs[chan]

            mask_chan = ma.masked_where(self.colony_mask == 0, chan_img)
            masked_chan =  ma.filled(mask_chan, fill_value=0)

            p2, p98 = np.percentile(ma.compressed(mask_chan), [2, 98])

            img_rescale_2 = exposure.rescale_intensity(masked_chan, in_range=(p2, p98))

            chan_list.append(img_rescale_2)
        
        combine = np.add.reduce(chan_list, dtype='uint8')        
        
        # calculate moments of gray image
        M = cv2.moments(combine)

        # calculate x,y coordinate of center
        cX = int(M["m10"] / M["m00"])
        cY = int(M["m01"] / M["m00"])

        self.center_x = cX
        self.center_y = cY

        if plot == True:
            fig, axes = plt.subplots()
            #fig.set_size_inches()
            
            axes.imshow(combine)
            axes.plot(cX, cY, marker="o", markersize=10, markeredgecolor="red", markerfacecolor="red")
            plt.show()
            plt.close()

    
    def colony_detect(self, chan_name, plot=False):
        img = self.imgs[chan_name]

        # Create a mask for gaps in tiling
        mask = np.zeros(img.shape[:2], dtype="uint8")
        mask[img != 0] = 1

        closing = process_BF(img, mask, self.ksize, plot=False)

        max_contour = get_contours(closing)
        hull = cv2.convexHull(max_contour)

        # Make mask for colony
        c_mask = np.zeros(closing.shape)
        cv2.drawContours(c_mask, [hull], 0, 1, -1)

        self.colony_mask = c_mask
        self.colony_contour = max_contour
        self.colony_hull = hull
        self.colony_area = cv2.contourArea(max_contour)

        if plot == True:
            fig, axes = plt.subplots(1,3)

            axes[0].imshow(img, cmap='gray')
            axes[0].axis('off')

            axes[1].imshow(closing, cmap='gray')
            axes[1].axis('off')

            axes[2].imshow(c_mask)
            axes[2].axis('off')

            plt.show()
            plt.close()
    
    def segmentation(self, chan_keys, plot=False):
        # Check that keys are correct
        if all([k in self.imgs.keys() for k in chan_keys]) == False:
            print('Missing or misspelled key...')
            return

        chan_list = []
        # Go through each channel, process using area inside foreground mask
        for chan in chan_keys:
            chan_img = self.imgs[chan]
            mask_chan = ma.masked_where(self.colony_mask == 0, chan_img)
            masked_chan =  ma.filled(mask_chan, fill_value=0)

            p2, p98 = np.percentile(ma.compressed(mask_chan), [2, 98])

            img_rescale_2 = exposure.rescale_intensity(masked_chan, in_range=(p2, p98))

            blurred = cv2.GaussianBlur(img_rescale_2, self.ksize, 0)

            chan_list.append(blurred)

        merged_img = cv2.merge(chan_list)
        res2 = segmentation(merged_img)
        
        self.segment = res2

        if plot == True:
            io.imshow(res2[:,:,0])
            plt.show()
            plt.close()
    
    def export(self):
        out = {}

        out['combo'] = self.combo
        out['time'] = self.time
        out['rep'] = self.rep
        out['center_x'] = self.center_x
        out['center_y'] = self.center_y
        out['colony_hull'] = self.colony_hull
        out['segmentation'] = self.segment
        out['colony_area'] = self.colony_area

        return(out)
        


def process_BF(img, mask, ksize,plot=False):
    # invert intensity for thresholding
    img = util.invert(img)
    
    # reassign values where gaps in stitching
    mask_chan = ma.masked_where(mask == 0, img)
    p2, p98 = np.percentile(ma.compressed(mask_chan), [2, 98])
    
    img[mask==0] = p2

    # Blur to remove noise
    blurred = cv2.blur(img, ksize)
    #blurred = cv2.medianBlur(img,5)

    # increase contrast by rescaling or CLAHA
    low_contrast = exposure.is_low_contrast(blurred)

    if low_contrast == True:
        clahe = cv2.createCLAHE(clipLimit = 1)
        img_rescale_2 = clahe.apply(blurred)
        #print('low contrast')
    else:
        img_rescale_2 = exposure.rescale_intensity(blurred, in_range=(p2, p98))

    # Global thresholding
    thresh, ret = cv2.threshold(img_rescale_2, 0 ,255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Getting the kernel to be used in Top-Hat
    filterSize =(5, 5)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, filterSize)

    # perform opening to remove noise
    #opening = cv2.morphologyEx(ret, cv2.MORPH_OPEN, kernel)

    # closing to fill some holes
    closing = cv2.morphologyEx(ret, cv2.MORPH_CLOSE, kernel)

    if plot == True:
        fig, axes = plt.subplots(1,3)

        axes[0].imshow(img, cmap='gray')
        axes[1].imshow(img_rescale_2, cmap='gray')
        axes[2].imshow(closing, cmap='gray')

        plt.show()
        plt.close()
    return(closing)
    
def get_contours(opening):
    # find the contours in the binary image
    contours, hierarchy = cv2.findContours(opening, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    #print(len(contours), "objects were found in this image.")

    # Find the index of the largest contour
    areas = [cv2.contourArea(c) for c in contours]
    max_index = np.argmax(areas)
    max_contour=contours[max_index]

    return(max_contour)

def segmentation(merged_img):
    # Convert M x N x F to Q x F where Q = M * N
    vectorized = merged_img.reshape(merged_img.shape[0]*merged_img.shape[1], merged_img.shape[2])
    
    # convert to float
    V = np.float32(vectorized)

    # define criteria and apply kmeans()
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    ret,label,center=cv2.kmeans(V,3,None,criteria,10,cv2.KMEANS_RANDOM_CENTERS)

    # Now convert back into uint8, and make original image
    center = np.uint8(center)
    res = center[label.flatten()]
    res2 = res.reshape((merged_img.shape))

    return(res2)



