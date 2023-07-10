#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jub  14 2023

@author: vynguyen
"""
import pickle
import os

def dump_pickle(re_dict, out_path):
    with open(out_path, 'wb') as f:  # open a text file
        pickle.dump(re_dict, f) # serialize the list
    #print("Object pickled!")

def load_pickle(in_path):
    with open(in_path, 'rb') as f:
        data = pickle.load(f)
    return(data)

def make_dir(out_dir):
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

        print(f'Created directory: {out_dir}')
    else:
        print('Directory already exists')

