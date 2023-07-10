#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr  6 02:05:36 2023

@author: vynguyen
"""

import numpy as np
import cv2
from skimage import exposure, io, util, filters
import matplotlib.pyplot as plt
from numpy import ma


class range_expansion:
    def __init__(self, combo, rep, time):
        self.imgs = {}
        self.combo = combo
        self.time = time
        self.rep = rep
        self.bw = {}

    def read_channel(self, chan_name, path, plot=False, bright_field=False):
        img = cv2.imread(rf"{path}", cv2.IMREAD_GRAYSCALE)

        #down = cv2.pyrDown(img)

        self.imgs[chan_name] = img

        if bright_field==True:
            if  hasattr(self, 'BF_key'):
                print(f'Bright Field channel already chosen as {self.BF_key}')
                return
            else:
                self.BF_key = chan_name

        if plot == True:
            if bright_field == True:
                out_img = util.invert(img)
            else:
                out_img = img

            io.imshow(out_img)
            plt.title(f'{self.combo} rep={self.rep} t={self.time} ({chan_name})')
            plt.show()
            plt.close()

    def display_channel(self, chan_name):
        """
        Function to display channel that has been read into the range expansion object
        """
        io.imshow(self.imgs[chan_name])
        plt.title(f'{self.combo} rep={self.rep} t={self.time} ({chan_name})')
        plt.show()
        plt.close()
        
    def binarize_chan(self, chan_name, plot = False, filter_size = (9,9)):
        img = self.imgs[chan_name]
        
        # clahe = cv2.createCLAHE(clipLimit = 1)
        # img_rescale_2 = clahe.apply(img)
        # img_rescale_2 = exposure.rescale_intensity(img, in_range=(min_i, max_i))
        blurred = cv2.blur(img, (9,9))

        #clahe = cv2.createCLAHE(clipLimit = 2, tileGridSize=(8,8))

        #img_rescale_2 = clahe.apply(blurred)

        thresh_im = cv2.adaptiveThreshold(blurred,255,
                                          cv2.ADAPTIVE_THRESH_MEAN_C, 
                                          cv2.THRESH_BINARY,199,0)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, filter_size)
        tophat = thresh_im - cv2.morphologyEx(thresh_im, cv2.MORPH_TOPHAT, kernel)

        if plot == True:
            fig, axes = plt.subplots(1,2)
            fig.set_size_inches(10,5)

            axes[0].imshow(blurred, cmap='gray')
            axes[0].axis('off')

            axes[1].imshow(tophat, cmap='gray')
            axes[1].axis('off')

            plt.title(f'{self.combo} rep={self.rep} t={self.time} ({chan_name})')
            plt.show()
            plt.close()

        return(tophat)

    def get_sectors(self, chan_name ,plot=False):
        img = self.imgs[chan_name]

        thresh_im = self.binarize_chan(chan_name, plot=plot)

        mask_chan = ma.masked_where(self.colony_mask == 0, thresh_im)
        masked_chan =  ma.filled(mask_chan, fill_value=0)
        self.bw[chan_name] = masked_chan

        if plot == True:
            fig, axes = plt.subplots(1,3)
            fig.set_size_inches(15,5)

            axes[0].imshow(img, cmap='gray')
            axes[0].axis('off')

            axes[1].imshow(thresh_im, cmap='gray')
            axes[1].axis('off')

            axes[2].imshow(masked_chan, cmap='gray')
            axes[2].axis('off')

            plt.title(f'{self.combo} rep={self.rep} t={self.time} ({chan_name})')
            plt.show()
            plt.close()

    def colony_center(self, chan_keys, plot=False):
        chan_list = []
        # Go through each channel, process using area inside foreground mask
        for chan in chan_keys:
            
            if chan == self.BF_key:
                chan_img = util.invert(self.imgs[chan])
                #chan_img = self.imgs[chan]
            else:
                chan_img = self.imgs[chan]

            mask_chan = ma.masked_where(self.colony_mask == 0, chan_img)
            masked_chan =  ma.filled(mask_chan, fill_value=0)

            p2, p98 = np.percentile(ma.compressed(mask_chan), [2, 98])

            #p2, p98 = np.percentile(ma.compressed(chan_img), [2, 98])

            img_rescale_2 = exposure.rescale_intensity(masked_chan, in_range=(p2, p98))

            #img_rescale_2 = exposure.rescale_intensity(chan_img, in_range=(p2, p98))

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

            plt.title(f'{self.combo} rep={self.rep} t={self.time}')
            plt.show()
            plt.close()

    def colony_edges(self, chan_name, plot=False, kernel = np.ones((5,5),np.uint8)):
        img = self.imgs[chan_name]
        # detect edge of colony
        thresh, thresh_im = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        edges = perform_canny_edge_detection(thresh_im)
        
        # define a structuring element
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))
        
        #closing = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        # apply the dilation operation to the edged image
        dilate = cv2.dilate(edges, kernel, iterations=3)
 
        max_contour = get_contours(dilate)
        hull = cv2.convexHull(max_contour)

        # Make mask for colony
        c_mask = np.zeros(img.shape)
        cv2.drawContours(c_mask, [hull], 0, 1, -1)

        self.colony_mask = c_mask
        self.colony_contour = max_contour
        self.colony_hull = hull
        self.colony_area = cv2.contourArea(max_contour)

        if plot == True:
            fig, axes = plt.subplots(1,3)
            fig.set_size_inches(30,10)

            axes[0].imshow(img, cmap='gray')
            axes[0].axis('off')

            axes[1].imshow(dilate, cmap='jet')
            axes[1].axis('off')

            axes[2].imshow(c_mask)
            axes[2].axis('off')

            plt.title(f'{self.combo} rep={self.rep} t={self.time} ({chan_name})')
            plt.show()
            plt.close()
    
    def segmentation(self, chan_keys, plot=False):
        # Check that keys are correct
        if all([k in self.imgs.keys() for k in chan_keys]) == False:
            print('Missing or misspelled key...')
            return

        chan_list = [self.imgs[chan] for chan in chan_keys]
        # Go through each channel, process using area inside foreground mask
        #for chan in chan_keys:
        #    chan_img = self.imgs[chan]
        #    mask_chan = ma.masked_where(self.colony_mask == 0, chan_img)
        #    masked_chan =  ma.filled(mask_chan, fill_value=0)
        #
        #    chan_list.append(masked_chan)

        merged_img = cv2.merge(chan_list)
        res2 = segmentation(merged_img)
        
        self.segment = res2

        if plot == True:
            plt.imshow(res2[:,:,0])
            plt.title(f'{self.combo} rep={self.rep} t={self.time}')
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

## Function to automatically select upper and lower thresholds for canny edge detection
def perform_canny_edge_detection(image):
    # Estimate the upper and lower thresholds using auto thresholding
    mean = np.mean(image)
    mad = np.mean(np.abs(image - mean))
    lower_threshold = int(max(0, mean - (2.5 * mad)))
    upper_threshold = int(min(255, mean + (2.5 * mad)))
    # Perform Canny edge detection
    edges = cv2.Canny(image, lower_threshold, upper_threshold)

    return edges


## Function to process on the BF channel of range expansion images
def process_BF(img, plot=False):
    # invert intensity for thresholding
    img = util.invert(img)
    
    blurred = cv2.blur(img,5)

    # increase contrast by rescaling or CLAHA
    low_contrast = exposure.is_low_contrast(blurred)

    if low_contrast == True:
        clahe = cv2.createCLAHE(clipLimit = 1)
        img_rescale_2 = clahe.apply(blurred)
        print('low contrast')
    else:
        p2, p98 = np.percentile(ma.compressed(blurred), [2, 98])
        img_rescale_2 = exposure.rescale_intensity(blurred, in_range=(p2, p98))

    if plot == True:
        fig, axes = plt.subplots(1,2)

        axes[0].imshow(img, cmap='gray')
        axes[1].imshow(img_rescale_2, cmap='gray')

        plt.show()
        plt.close()
    return(img_rescale_2)
    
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

def img_hist(img):
    #self.im_slice_norm = self.norm_im(self.im_slice)
    hist, bins = exposure.histogram(img)
    img_cdf, bins_cdf = exposure.cumulative_distribution(img)
    
    ax1 = plt.subplot()
    l1, = ax1.plot(bins_cdf, img_cdf, 'r-.', alpha=0.6)
    
    ax2 = ax1.twinx()
    l2, = ax2.plot(bins, hist, 'k')

    plt.legend([l1, l2], ["CDF", "Histogram"])

    plt.show()
    plt.close()