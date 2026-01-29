# -*- coding: utf-8 -*-
"""
Created on Mon Jan 26 19:24:29 2026

@author: anonymous
"""

from tqdm import tqdm
import os
import csv
import numpy as np
import glob
import os


def get_dataset(data_name, n=5000, m=10, freqs=10, t_range=10):
    
    #print("I got here")
    
    # Awful, awful code that's repeated a bunch of times, sorry.
    #
    # Given a dataset name, check if there is a pre-processed version of it already saved
    # If yes, just return that pre-processed version
    # If not, load the dataset in line-by-line and process each line.
    #
    # All datasets can be found at the UCI ML Repository and we have included links to download them
    # These links lead to zip files that have to be put into dataset/dataset_name/blah_blah.zip and then unzipped.
    # The human activity dataset required extra set up where we stitched together all of the files into a single one.
    if data_name == 'greenhouse':
        
        pickled_path = os.path.join('data', 'greenhouse', 'ghg_data', 'power_consumption.npy')
        
    # 1. Setup paths
    folder_path = 'data/greenhouse/ghg_data/'
    files = sorted(glob.glob(os.path.join(folder_path, "*.dat")))

    # Dimensions
    depth = len(files) # 2919
    rows = 16
    cols = 327

    # 2. Pre-allocate the 3D array (Depth, Rows, Columns)
    data_3d = np.empty((depth, rows, cols))

    # 3. Load files into the 3D structure
    for i, file_path in enumerate(files):
        try:
            # 'filling_values=0' helps if a specific file is missing a column
            # 'loose=True' and 'invalid_raise=False' can help skip bad lines if necessary
            data = np.genfromtxt(file_path)
        
            # Check if the shape matches (15, 327)
            if data.shape == (rows, cols):
                data_3d[i, :, :] = data
            else:
                print(f"File {file_path} has wrong shape: {data.shape}")
                
            
        except Exception as e:
           print(f"Error reading {file_path}: {e}")
        

    print(f"Final 3D array shape: {data_3d.shape}")
    
    new_array = data_3d.reshape(2920, -1)
    
    data_matrix_transposed = new_array.T
    
    print(f"Final DD array shape: {data_matrix_transposed.shape}")


    # folder_path = 'data/greenhouse/ghg_data/'
    
    # file_pattern = os.path.join(folder_path, "*.dat")
    # file_list = sorted(glob.glob(file_pattern))
    # files = sorted(glob.glob(file_path)) 
    
    # total_files = 2919
    # entries_per_file = 16 * 327 
    # final_matrix = np.zeros((total_files, entries_per_file))
    
    # for i, file_path in enumerate(file_list):
    # # Load the 15x327 grid
    #     data = np.loadtxt(file_path) 
    
    # # Flatten it to 1D and place it in the i-th row of our master matrix
    #     final_matrix[i, :] = data.flatten()

    # print("Done!")
    # print(f"Final Matrix Shape: {final_matrix.shape}")
    
#     #print("I got here")
    
#     total_files = 2919
#     entries_per_file = 15 * 327
#     final_matrix = np.zeros((total_files, entries_per_file))

# print(f"Reading {total_files} files...")

        
#     data_list = []
    
#     #print("I got here")


#     for f in files:
        
#         print("I got here")
        
#         file_data = np.loadtxt(f)
        
#         print("I got here")
    
#         # Flatten the 15x327 array into a 1D array of 4905 elements
#         flattened_row = file_data.reshape(-1)
        
#         print("I got here")
    
#         data_list.append(flattened_row)
        
#         print("I got here")

#     # 3. Create the final matrix
#     data_matrix = np.vstack(data_list)
#     data_matrix_transposed = data_matrix.T
    
#     #print("I got here")


    return data_matrix_transposed


    # elif data_name == 'metro':
    #     # downloaded from https://archive.ics.uci.edu/dataset/791/metropt+3+dataset
    #     pickled_path = os.path.join('datasets', 'metro', 'metro.npy')
    #     if os.path.exists(pickled_path):
    #         print('Loading pickled dataset from path {}'.format(pickled_path))
    #         dataset = np.load(pickled_path, allow_pickle=True)[()]
    #         return dataset['curves']
    #     print('Could not find pickled dataset at {}. Loading from txt file and pickling...'.format(pickled_path))

    #     data_path = os.path.join('datasets', 'metro', 'MetroPT3(AirCompressor).csv')
    #     rows = 1516948
    #     points = []
        
    #     with open(data_path, 'r') as f:
    #         for i, line in tqdm(enumerate(f), total=rows):
    #             if i == 0:
    #                 # First line of the dataset is variable names
    #                 continue

    #             try:
    #                 line_vals = line.split(',')
    #                 line_vals = line_vals[2:] # Ignore date and time information
    #                 line_vals[-1] = line_vals[-1][:-2] # Get rid of new-line character at the end of the line
    #                 line_vals = np.array([float(line_val) for line_val in line_vals])
    #                 points.append(line_vals)
    #             except ValueError:
    #                 # If we couldn't read this line in for some reason, just skip it
    #                 continue

    #     points = np.array(points)
    #     if len(points) % m != 0:
    #         points = points[:-(len(points)%m)] # Get the length of the dataset to be a multiple of m
    #     points -= np.min(points, axis=0)
    #     points /= np.max(points, axis=0)

    #     curves = np.reshape(points, [int(len(points) / m), m, -1])

    #     np.save(pickled_path, {'curves': curves})
    #     return curves


    # elif data_name == 'drinking':
    #     # downloaded from https://archive.ics.uci.edu/dataset/515/bar+crawl+detecting+heavy+drinking
    #     pickled_path = os.path.join('datasets', 'drinking', 'drinking.npy')
    #     if os.path.exists(pickled_path):
    #         print('Loading pickled dataset from path {}'.format(pickled_path))
    #         dataset = np.load(pickled_path, allow_pickle=True)[()]
    #         return dataset['curves']
    #     print('Could not find pickled dataset at {}. Loading from txt file and pickling...'.format(pickled_path))

    #     data_path = os.path.join('datasets', 'drinking', 'all_accelerometer_data_pids_13.csv')
    #     rows = 14057565
    #     points = []
        
    #     with open(data_path, 'r') as f:
    #         for i, line in tqdm(enumerate(f), total=rows):
    #             if i <= 3:
    #                 # First several lines of the dataset is variable names
    #                 continue

    #             try:
    #                 line_vals = line.split(',')
    #                 line_vals = line_vals[2:] # Ignore date and time information
    #                 line_vals[-1] = line_vals[-1][:-2] # Get rid of new-line character at the end of the line
    #                 line_vals = np.array([float(line_val) for line_val in line_vals])
    #                 points.append(line_vals)
    #             except ValueError:
    #                 # If we couldn't read this line in for some reason, just skip it
    #                 continue

    #     points = np.array(points)
    #     if len(points) % m != 0:
    #         points = points[:-(len(points)%m)] # Get the length of the dataset to be a multiple of m
    #     points -= np.min(points, axis=0)
    #     points /= np.max(points, axis=0)

    #     curves = np.reshape(points, [int(len(points) / m), m, -1])
    #     print(curves.shape)

    #     np.save(pickled_path, {'curves': curves})
    #     return curves


    # elif data_name == 'human_activity':

    #     # downloaded from https://archive.ics.uci.edu/dataset/780/har70
    #     pickled_path = os.path.join('datasets', 'human_activity', 'human_activity.npy')
    #     if os.path.exists(pickled_path):
    #         print('Loading pickled dataset from path {}'.format(pickled_path))
    #         dataset = np.load(pickled_path, allow_pickle=True)[()]
    #         return dataset['curves']
    #     print('Could not find pickled dataset at {}. Loading from txt file and pickling...'.format(pickled_path))

    #     # har70.csv is a concatenation of all the files in har70plus/5__.csv with the first lines removed
    #     data_path = os.path.join('datasets', 'human_activity', 'har70.csv')
    #     rows = 2259597
    #     points = []
        
    #     with open(data_path, 'r') as f:
    #         for i, line in tqdm(enumerate(f), total=rows):
    #             if i <= 1:
    #                 # First several lines of the dataset is variable names
    #                 continue

    #             try:
    #                 line_vals = line.split(',')
    #                 line_vals = line_vals[1:-1] # Ignore timestamp and label information
    #                 line_vals[-1] = line_vals[-1][:-2] # Get rid of new-line character at the end of the line
    #                 line_vals = np.array([float(line_val) for line_val in line_vals])
    #                 points.append(line_vals)
    #             except ValueError:
    #                 # If we couldn't read this line in for some reason, just skip it
    #                 continue

    #     points = np.array(points)
    #     if len(points) % m != 0:
    #         points = points[:-(len(points)%m)] # Get the length of the dataset to be a multiple of m
    #     points -= np.min(points, axis=0)
    #     points /= np.max(points, axis=0)

    #     curves = np.reshape(points, [int(len(points) / m), m, -1])
    #     print(curves.shape)

    #     np.save(pickled_path, {'curves': curves})
    #     return curves


    # elif data_name == 'gas_sensors':

    #     # downloaded from https://archive.ics.uci.edu/dataset/362/gas+sensors+for+home+activity+monitoring
    #     pickled_path = os.path.join('datasets', 'gas_sensors', 'gas_sensors.npy')
    #     if os.path.exists(pickled_path):
    #         print('Loading pickled dataset from path {}'.format(pickled_path))
    #         dataset = np.load(pickled_path, allow_pickle=True)[()]
    #         return dataset['curves']
    #     print('Could not find pickled dataset at {}. Loading from txt file and pickling...'.format(pickled_path))

    #     data_path = os.path.join('datasets', 'gas_sensors', 'HT_Sensor_dataset.dat')
    #     rows = 928992
    #     points = []
        
    #     with open(data_path, 'r') as f:
    #         for i, line in tqdm(enumerate(f), total=rows):
    #             if i <= 1:
    #                 # First several lines of the dataset is variable names
    #                 continue

    #             try:
    #                 line_vals = line.split('  ')
    #                 line_vals = line_vals[2:] # Ignore timestamp and label information
    #                 line_vals[-1] = line_vals[-1][:-2] # Get rid of new-line character at the end of the line
    #                 line_vals = np.array([float(line_val) for line_val in line_vals])
    #                 points.append(line_vals)
    #             except ValueError:
    #                 # If we couldn't read this line in for some reason, just skip it
    #                 continue

    #     points = np.array(points)
    #     if len(points) % m != 0:
    #         points = points[:-(len(points)%m)] # Get the length of the dataset to be a multiple of m
    #     points -= np.min(points, axis=0)
    #     points /= np.max(points, axis=0)

    #     curves = np.reshape(points, [int(len(points) / m), m, -1])
    #     print(curves.shape)

    #     np.save(pickled_path, {'curves': curves})
    #     return curves

    # elif data_name == 'frequency_synthetic':
    #     return get_frequency_synthetic(n, m, freqs, t_range)
    # elif data_name == 'polynomials':
    #     return get_polynomials(n, m, freqs, t_range)
    # else:
    #     raise ValueError('Unknown dataset: {}'.format(data_name))


# These are synthetic datasets we played around with for the visualization:

# def get_frequency_synthetic(n, m, num_freqs=10, t_range=10, vert_offset_scalar=60, horiz_offset_scalar=5):
#     # Do random lines with a bunch of random frequencies adding together
#     dataset = np.zeros([n, m, 2])
#     for i in range(n):
#         freqs = np.array([2**i for i in range(num_freqs)]) * np.random.rand(num_freqs)
#         offsets = np.random.rand(num_freqs) * 2 * np.pi
#         c = np.random.rand(num_freqs) * 5
#         vert_offset = (np.random.rand() - 0.5) * vert_offset_scalar
#         horiz_offset = (np.random.rand() - 0.5) * horiz_offset_scalar
#         for j, t in enumerate(np.arange(0, t_range, t_range/float(m))):
#             data_point = vert_offset
#             for k in range(num_freqs):
#                 data_point += c[k] * np.sin(offsets[k] + t/freqs[k])

#             dataset[i, j, 0] = t + horiz_offset
#             dataset[i, j, 1] = data_point

#     return dataset

# def get_polynomials(n, m, power=5, t_range=5):
#     # Trying to make curves out of polynomials but the values grow way too much in y to be interesting
#     dataset = np.zeros([n, m, 2])
#     for i in range(n):
#         c = np.random.rand(power) * 2 - 1
#         offset = np.random.rand() * t_range
#         for j, t in enumerate(np.arange(0, t_range, t_range/float(m))):
#             data_point = 0
#             for p in range(power):
#                 data_point += c[p] * (t - offset)**p

#             dataset[i, j, 0] = t
#             dataset[i, j, 1] = data_point

#     return dataset

