# -*- coding: utf-8 -*-
"""
Created on Mon Jan 26 19:20:58 2026

@author: anonymous
"""

from utils import get_dist_mat
from tqdm import tqdm
import numpy as np
from sklearn.decomposition import PCA

from sklearn.manifold import TSNE

from sklearn.manifold import MDS

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import time

from get_data import get_dataset

def myMDS(dataset, k):

    # 1. Initialize UMAP
    # n_neighbors: Controls local vs global structure (usually 5 to 50)
    # min_dist: Controls how tightly points are packed (usually 0.001 to 0.5)
    mds = MDS(n_components=k, max_iter=300, eps=1e-3, random_state=42)
    # 2. Fit and transform
    return mds.fit_transform(dataset)
    


def myPCA(dataset, k):

    pca = PCA(n_components=k)
    return pca.fit_transform(dataset)

def myRP(dataset, k):
    
    n, d = dataset.shape
    
    G = np.random.normal(0, 1/np.sqrt(k), size=(d, k))
    
    projected_data = np.dot(dataset, G)
    
    return projected_data

# def myTSNE(dataset, k):
#     tsne = TSNE(n_components=k, 
#             perplexity=30.0, 
#             n_iter=1000, 
#             learning_rate='auto', 
#             init='pca') # Initializing with PCA often yields better results

#     # 2. Fit and transform
#     return tsne.fit_transform(dataset)

def terminalembeddingtestrun():
    n = 11
    m = 5
    d = 50
    freqs = 5
    t_range = 5
    component_counts = [5,10,20] 

    
    #generate points
    dataset = np.zeros((n*m,d))
    for i in range(n):
        for j in range(m):
            for k in range(d):
                val = np.random.normal(0, 1)
                dataset[i*j+j,k] = val
                #print("Row ", i+j)
    
    #print(dataset[6*5])
    distance = np.zeros(n-1)
    for i in range(n-1):
        distance[i] = frechet(dataset, i*5, (n-1)*5, 5)
        #print(dataset[i*5])
        #print("Distance at ", i,":", distance[i])
    
    length = len(component_counts)
    DIST=np.zeros((length, n-1))
    ERP=np.zeros((length, n-1))
    
                
    for i in range(len(component_counts)):
        query = dataset[10*5 : 11*5 + 1].copy()
        terminals = np.concatenate((dataset[:10*5], dataset[11*5 + 1:]), axis=0)

        
        U, S, Vh = np.linalg.svd(terminals, full_matrices=True)
        embeddedquery = np.dot(np.dot(query,Vh),Vh.T)
#       print("shape of embedded", embeddedquery.shape)
        difference = query - embeddedquery
        dataset[-len(difference):, :] -= difference
#       print("shape of difference", difference.shape)
#       print("shape of U", U.shape)

        
        U, S, Vh = np.linalg.svd(difference, full_matrices=True)
        S = np.ones(5)
        Sigma = np.zeros((m, d))
        np.fill_diagonal(Sigma, S)
        A = U @ Sigma @ Vh

        difference = np.dot(difference,A.T)
        
        diff = np.zeros((n*m,m))
        diff[-len(difference):, :] += difference
        datasetRP = myRP(dataset, component_counts[i])
        datasetRP = np.hstack((datasetRP, diff))
        for j in range(n-1):
            DIST[i,j] = frechet(datasetRP, j*5, 10*5, 5)
            print("Distance",DIST[i,j])
            if DIST[i,j]==0.0:
                ERP[i,j] = 1
            else:
                ERP[i,j] = max(distance[j]/DIST[i,j],DIST[i,j]/distance[j]) 
            print("Error",ERP[i,j])
        
    
    for i in range(len(component_counts)):
        print("Average error with ", component_counts[i], " dimensions: ", np.mean(ERP[i]))
        print("Maximum error with ", component_counts[i], " dimensions: ", np.max(ERP[i]))
    errors = np.zeros((len(component_counts),2))
    for i in range(len(component_counts)):
        errors[i] = [np.mean(ERP[i]),np.max(ERP[i])]
    print(errors)
    
    return errors


def frechet(dataset, i, j, m):
    # Calculate the frechet distance between two curves.
    # the cureves start at entry i an j in data set j and then continue for the next m steps
    #assert x.shape == y.shape
    #m = x.shape[0]
    #D = get_dist_mat(x, y)

    path_dists = np.zeros((m,m))
    for a in range(m):
        for b in range(m):
            if dataset[i+a].shape != dataset[j+b].shape:
                print("Entry ", i+a," has shape ", dataset[i+a].shape,  " and entry ", j+b," has shape ", dataset[j+b].shape)
            if a == 0 and b == 0:
                # Fill in the top-left corner
                path_dists[0, 0] = np.linalg.norm(dataset[i] - dataset[j])
            elif a == 0:
                # Fill in the top row
                path_dists[a, b] = max(path_dists[a, b-1], np.linalg.norm(dataset[i] - dataset[j+b]))
            elif b == 0:
                # Fill in the top row
                path_dists[a, b] = max(path_dists[a-1, b], np.linalg.norm(dataset[i+a] - dataset[j]))
            else:
                # Fill in everything else
                path_dists[a, b] = min(path_dists[a-1, b], path_dists[a-1, b-1], path_dists[a, b-1])
                path_dists[a, b] = max(path_dists[a, b], np.linalg.norm(dataset[i+a] - dataset[j+b]))

    return path_dists[-1, -1]

# def discrete_frechet(x, y):
#     # Calculate the discrete frechet distance between two curves x and y using dynamic programming:
#     #   - We first get the full set of m^2 pairwise distances between the two curves
#     #   - We now build up a matrix path_dists from top-left to bottom-right.
#     #       - path_dists[i, j] represents the Frechet distance up to vertices x^i and y^j in the curve
#     #       - At each step, it's either 
#     #           - the previous Frechet distance (if that is bigger than the dist between these two vertices)
#     #           - or its the distance between these two vertices
#     assert x.shape == y.shape
#     m = x.shape[0]
#     D = get_dist_mat(x, y)

#     path_dists = np.zeros_like(D)
#     for i in range(m):
#         for j in range(m):
#             if i == 0 and j == 0:
#                 # Fill in the top-left corner
#                 path_dists[0, 0] = D[0, 0]
#             elif i == 0:
#                 # Fill in the top row
#                 path_dists[i, j] = max(path_dists[i, j-1], D[i, j])
#             elif j == 0:
#                 # Fill in the top row
#                 path_dists[i, j] = max(path_dists[i-1, j], D[i, j])
#             else:
#                 # Fill in everything else
#                 path_dists[i, j] = min(path_dists[i-1, j], path_dists[i-1, j-1], path_dists[i, j-1])
#                 path_dists[i, j] = max(path_dists[i, j], D[i, j])

#     return path_dists[-1, -1]

# def kmeans_pp(dataset, k, z=2):
#     # Solve kmeans++ over the discrete frechet dataset
#     #   - We implement it generally for k but note that it is usually used for 2*k vertices, since
#     #     that would give you an O(1)-approx over the k-means problem at k = k.
#     n = dataset.shape[0]
#     centers = []
#     costs = np.ones(n)
#     assignments = np.zeros(n)

#     for i in tqdm(range(k), total=k):
#         if i == 0:
#             new_center = np.random.choice(n)
#         else:
#             new_center = np.random.choice(n, p=costs/np.sum(costs))
#         centers.append(new_center)

#         for j, p in enumerate(dataset):
#             dist = discrete_frechet(p, dataset[new_center])
#             if dist ** z < costs[j] or i == 0:
#                 costs[j] = dist ** z
#                 assignments[j] = i

#     # Centers is the indices of the centers in the original dataset
#     # costs is a length n vector of the cost of each point to its closest center
#     # assignments is a length n vector of the center's index in the dataset that this point belongs to
#     return centers, costs, assignments

# def get_mean_cluster_costs(k, costs, assignments):
#     # Mean cost of all the points in the cluster
#     # Return a length k vector of the costs of each cluster
#     mean_cluster_costs = np.zeros(k)
#     unique, cluster_sizes = np.unique(assignments, return_counts=True)
#     for i in range(k):
#         assert i in unique
#         for j, cost in enumerate(costs):
#             if assignments[j] == i:
#                 mean_cluster_costs[i] += cost
#         mean_cluster_costs[i] /= cluster_sizes[i]
#     return mean_cluster_costs

# def get_rings(costs, assignments, mean_cluster_costs, eps, k, z):
#     # Separate the dataset into rings based on the clusters.
#     # The premise of a ring is that it's all the points that contribute roughly the same amount their respective cluster
#     #   - i.e., a point might be in ring_{i, j} if it contributes 3% of cluster C_i's cost but in  ring_{i, j+1} if it contributes 6% of cluster C_i's cost

#     # Get the j values that we will use to separate rings
#     j_range = []
#     j = (eps / z) ** (2*z)
#     while j < (z / eps) ** (2 * z):
#         j_range.append(j)
#         j *= 2
#     j_range.append(j)
#     j_range = np.array(j_range)

#     # Num_rings is the number of cost brackets we are looking at for around each center
#     num_rings = len(j_range) + 1
    
#     rings = []
#     for i in range(k):
#         rings.append([])
#         for _ in range(num_rings):
#             rings[i].append([])

#     n = len(costs)
#     ring_costs = np.zeros((k, num_rings))
#     # Separate the points into rings
#     for i in range(n):
#         # center is the index in the dataset of center c_i
#         #   (we assume this center is in the dataset)
#         center = int(assignments[i])
#         if mean_cluster_costs[center] == 0:
#             rings[center][0].append(i)
#             continue

#         cost_ratio = costs[i] / mean_cluster_costs[center]
#         if cost_ratio == 0:
#             rings[center][0].append(i)
#             continue

#         j_index = 0
#         while j_index < len(j_range):
#             if cost_ratio < j_range[j_index]:
#                 break
#             j_index += 1

#         rings[center][j_index].append(i)
#         ring_costs[center, j_index] += costs[i]

#     # Ring costs is the cost of all the points in a ring
#     return rings, ring_costs, num_rings

# def get_groups(rings, ring_costs, num_rings, costs, eps, k, z):
#     # Separate the rings into groups
#     # Two rings are in the same group if their cost is roughly equivalent
#     b_range = []
#     b = (eps / (4 * z)) ** z
#     while b < 2:
#         b_range.append(b)
#         b *= 2
#     b_range.append(b)
#     b_range = np.array(b_range)
    
#     groups = []
#     for i in range(num_rings):
#         groups.append([])
#         for _ in range(len(b_range) + 1):
#             groups[i].append([])
#     cheap_groups = [[] for i in range(k)]

#     for i in range(len(rings)):
#         for j in range(len(rings[i])):
#             # The inner rings go into the cheap group
#             # The cheap group is everything that we will snap to the center
#             if j == 0:
#                 for element in rings[i][j]:
#                     cheap_groups[i].append(element)
#                 continue

#             # Get the cost of the ring with respect to all the j-th rings
#             cost_r_j = np.sum(ring_costs[:, j])
#             if cost_r_j == 0:
#                 assert not rings[i][j]
#                 continue
#             cost_ratio = k * ring_costs[i, j] / cost_r_j

#             # Find the group that this ring goes into
#             b_index = 0
#             while b_index < len(b_range):
#                 if cost_ratio < b_range[b_index]:
#                     break
#                 b_index += 1

#             # If a ring is this cheap, it goes in the cheap group
#             #   (even if it's not an inner ring)
#             if b_index == 0:
#                 for element in rings[i][j]:
#                     cheap_groups[i].append(element)
#                 continue

#             # Put everything from this ring into the group
#             for element in rings[i][j]:
#                 groups[j][b_index].append(element)

#     # Collect the matrix of groups into a single array
#     groups_list = []
#     for j in range(len(groups)):
#         for b in range(len(groups[j])):
#             if groups[j][b]:
#                 groups_list.append(groups[j][b])

#     group_costs = [0 for _ in groups_list]
#     for i, group in enumerate(groups_list):
#         for input_curve in group:
#             group_costs[i] += costs[input_curve]

#     return groups_list, cheap_groups, group_costs


# def group_sampling(
#     groups,
#     cheap_groups,
#     group_costs,
#     costs,
#     m,
#     k,
#     z,
#     eps,
#     coreset_size=None
# ):
#     # Sample from each group according to the cost of points in the groups

#     if coreset_size is None:
#         coreset_size = int(np.ceil(k * m / (eps ** 2)) / 10)

#     all_sample_inds = []
#     all_weights = []
#     for i, group in enumerate(groups):
#         if len(group) < coreset_size:
#             # Group sample indices is indices in the dataset of the points that belong to this group
#             group_sample_inds = np.array(group)
#             group_weights = np.ones_like(group_sample_inds)
#         else:
#             group_probs = np.zeros(len(group))
#             for j, input_curve in enumerate(group):
#                 group_probs[j] = costs[input_curve] / group_costs[i]
#             weights = 1 / (coreset_size * group_probs)

#             # Use np.random.choice to randomly sample from the representatives of a group
#             sample_indices = np.random.choice(len(group), size=coreset_size, replace=False, p=group_probs)
#             group_sample_inds = np.array(group)[sample_indices]
#             group_weights = weights[sample_indices]

#         all_sample_inds.append(group_sample_inds)
#         all_weights.append(group_weights)

#     for cheap_group in cheap_groups:
#         # The cheap groups are so small that any representative will work
#         all_sample_inds.append(np.array([cheap_group[0]]))
#         all_weights.append(np.array([len(cheap_group)]))

#     sample_inds = np.concatenate(all_sample_inds)
#     weights = np.concatenate(all_weights)

#     return sample_inds, weights

# def cost(points, weights, solution, z=2):
#     # Get the cost of a solution, with points accepting weights
#     costs = np.zeros([len(points), len(solution)])
#     for i, point in tqdm(enumerate(points), total=len(points)):
#         for j, center in enumerate(solution):
#             costs[i, j] = weights[i] * discrete_frechet(point, center) ** z
#     costs = np.min(costs, axis=1)
#     return np.sum(costs)

# def get_coreset(dataset, k, z, eps, return_centers=False, coreset_size=None):
#     print('Getting approximate solution...')
#     centers, costs, assignments = kmeans_pp(dataset, k=2*k, z=z)
#     print('Getting mean cluster costs...')
#     mean_cluster_costs = get_mean_cluster_costs(2*k, costs, assignments)

#     print('Getting rings...')
#     rings, ring_costs, num_rings = get_rings(costs, assignments, mean_cluster_costs, eps, 2*k, z)
#     print('Getting groups...')
#     groups, cheap_groups, group_costs = get_groups(rings, ring_costs, num_rings, costs, eps, 2*k, z)

#     print('Sampling from groups...')
#     sample_inds, weights = group_sampling(groups, cheap_groups, group_costs, costs, m, k, z, eps, coreset_size=coreset_size)
#     print('Coreset size is:', len(sample_inds))

#     if return_centers:
#         return sample_inds, weights, centers
#     return sample_inds, weights


# def check_coreset(data_name, n, m, freqs, t_range):
#     # If data_name is a real dataset, then n, m, etc. will be ignored
#     # Otherwise, these are used to specify the parameters of the synthetic dataset
#     dataset = get_dataset(data_name, n, m, freqs, t_range)

#     k = 5
#     z = 2
#     eps = 0.5
#     sample_inds, weights = get_coreset(dataset, k, z, eps)
#     samples = dataset[sample_inds]

#     print('Calculating error...')
#     candidate_sol = dataset[np.random.choice(len(dataset), k, replace=False)]
#     cost_data = cost(dataset, np.ones(len(dataset)), candidate_sol)
#     cost_coreset = cost(samples, weights, candidate_sol)
#     print(max(cost_data / cost_coreset, cost_coreset / cost_data))


# def make_example_plot(n, m, freqs, t_range):
#     """
#     Code to make an example figure of the group sampling results.
#     We first make a dataset of 5 overlapping clusters of curves that we will make a coreset from.
#     We then make the coreset and plot the curves, the centers, and the coreset.
#     """

#     # Get example dataset with k overlapping clusters
#     k = 5
#     slopes = [2, 5, -5, 12, -16]
#     intercepts = [100, 500, -200, -600, 0]
#     all_curves = []
#     for i in range(k):
#         dataset = get_dataset('frequency_synthetic', n, m, freqs, t_range)
#         for j in range(len(dataset)):
#             for t in range(m):
#                 dataset[j, t, 1] *= slopes[i]
#                 dataset[j, t, 1] += t * slopes[i]
#                 dataset[j, t, 1] += intercepts[i]
#         all_curves.append(dataset)
#     all_curves = np.concatenate(all_curves, axis=0)

#     # Get the coreset and its cost
#     sample_inds, weights, centers = get_coreset(
#         all_curves,
#         k=5,
#         z=2,
#         eps=0.5,
#         return_centers=True,
#         coreset_size=10
#     )
#     coreset = all_curves[sample_inds]
#     candidate_sol = all_curves[np.random.choice(len(all_curves), k, replace=False)]
#     cost_data = cost(all_curves, np.ones(len(all_curves)), candidate_sol)
#     cost_coreset = cost(coreset, weights, candidate_sol)
#     print(max(cost_data / cost_coreset, cost_coreset / cost_data))

#     # Plot the curves
#     ax = plt.subplot(1, 3, 1)
#     curve_colors = [
#         'slategray',
#         'teal',
#         'cyan',
#         'steelblue',
#         'cadetblue',
#     ]
#     for i, curve in enumerate(all_curves):
#         ax.plot(curve[:, 0], curve[:, 1], color=curve_colors[int(i/n)], alpha=0.1)
#     ax.get_xaxis().set_ticks([])
#     ax.get_yaxis().set_ticks([])
#     ax.get_xaxis().set_ticklabels([])
#     ax.get_yaxis().set_ticklabels([])

#     # Plot the centers
#     ax = plt.subplot(1, 3, 2)
#     for i, curve in enumerate(all_curves):
#         ax.plot(curve[:, 0], curve[:, 1], color='gray', alpha=0.05)
#     for i, center in enumerate(centers):
#         ax.plot(all_curves[center][:, 0], all_curves[center][:, 1], color='red', alpha=0.75)
#     ax.get_xaxis().set_ticks([])
#     ax.get_yaxis().set_ticks([])
#     ax.get_xaxis().set_ticklabels([])
#     ax.get_yaxis().set_ticklabels([])


#     # Plot the coreset
#     coreset_colors = [
#         'mediumorchid',
#         'purple',
#         'blueviolet',
#         'navy',
#         'thistle',
#     ]
#     ax = plt.subplot(1, 3, 3)
#     for i, curve in enumerate(coreset):
#         ax.plot(curve[:, 0], curve[:, 1], color=coreset_colors[int(sample_inds[i]/n)], alpha=0.25)
#     ax.get_xaxis().set_ticks([])
#     ax.get_yaxis().set_ticks([])
#     ax.get_xaxis().set_ticklabels([])
#     ax.get_yaxis().set_ticklabels([])



#     plt.show()





if __name__ == '__main__':
    component_counts = [5,10,20] 
    errors = np.zeros((3,2))
    for i in range(10):
         temp = terminalembeddingtestrun()
         for j in range(3):
             errors[j,0] += temp[j,0]
             if errors[j,1] < 10*temp[j,1]:
                 errors[j,1] = 10*temp[j,1]
             
    errors = errors.astype(float)
    errors /= 10
    for i in range(len(component_counts)):
        print("Average error with ", component_counts[i], " dimensions: ", errors[i,0])
        print("Maximum error with ", component_counts[i], " dimensions: ", errors[i,1])

'''
if __name__ == '__main__':
    n = 500
    m = 10
    freqs = 5
    t_range = 5
    component_counts = [5, 10, 20, 50, 100] 

    dataset = get_dataset('greenhouse', n, m, freqs, t_range)
    
    print("Dataset read successfully: ", dataset)
    
    #print("testing MDS")
    #datasetTSNE = myMDS(dataset,10)

    print("dimension reduction:")
    
    
    start_time = time.perf_counter()
    
    for i in range(len(component_counts)):
        datasetPCA = myPCA(dataset, component_counts[i])
                        
    end_time = time.perf_counter()
    durationPCA = end_time - start_time

    print(f"The task took {durationPCA:.4f} seconds.")
    
    start_time = time.perf_counter()
    
    for i in range(len(component_counts)):
        datasetRP = myRP(dataset, component_counts[i])
                        
    end_time = time.perf_counter()
    durationRP = end_time - start_time
    print(f"The task took {durationRP:.4f} seconds.")
'''

'''
if __name__ == '__main__':
    n = 500
    m = 10
    freqs = 5
    t_range = 5
    component_counts = [5, 10, 20, 50, 100] 

    dataset = get_dataset('greenhouse', n, m, freqs, t_range)
    
    print("Dataset read successfully: ", dataset)
    
    #print("testing MDS")
    #datasetTSNE = myMDS(dataset,10)

    D = np.zeros((16,16))
    
    for j in range(16):
        for k in range(16):
            if j==k:
                continue
            else:
                D[j,k] = frechet(dataset, j*327, k*327, 100)
                
    with open('D.txt', 'w') as f:
        for row in D:
            # Convert each element to string and join with commas
            line = ",".join(map(str, row))
            f.write(line + "\n")
    
    print("Distances read out are: ", D)
 
                
    DPCA,DRP,DTSNE = np.zeros((len(component_counts),16,16)), np.zeros((len(component_counts),16,16)), np.zeros((len(component_counts),16,16))
    EPCA,ERP,ETSNE = np.ones((len(component_counts),16,16)), np.ones((len(component_counts),16,16)), np.ones((len(component_counts),16,16))    
    
    print("dimension reduction:")
    
    for i in range(len(component_counts)):
        datasetPCA = myPCA(dataset, component_counts[i])
        datasetRP = myRP(dataset, component_counts[i])
        #datasetTSNE = myMDS(dataset,component_counts[i])
        
        print("Computing distortion for ", component_counts[i], " dimensions")
        
        
        #maxerror = np.zeros((len(component_counts),2))
        #averageerror = np.zeros((len(component_counts),2))
        
        print("dataset dimensions: ",dataset.shape)
        
        for j in range(16):
            for k in range(16):
                if j==k:
                        continue
                else:
                    DPCA[i,j,k] = frechet(datasetPCA, j*327, k*327, 100)
                    DRP[i,j,k] = frechet(datasetRP, j*327, k*327, 100)
                    #DTSNE[i,j,k] = frechet(datasetTSNE, j*327, k*327, 100)
                    
                    EPCA[i,j,k] = max(D[j,k]/DPCA[i,j,k],DPCA[i,j,k]/D[j,k]) 
                    ERP[i,j,k] = max(D[j,k]/DRP[i,j,k],DRP[i,j,k]/D[j,k]) 
                    #ETSNE[i,j,k] = max(D[j,k]/DTSNE[i,j,k],DTSNE[i,j,k]/D[j,k]) 
                    #print("distances for curves ", j," and ", k, ":", D[j,k],DPCA[i,j,k],DRP[i,j,k])
                
                    # for h in range(2):
                    
                    #     errpca = max(D[j,k]/DPCA[i,j,k],DPCA[i,j,k]/D[j,k]) 
                    #     errrp = max(D[j,k]/DRP[i,j,k],DRP[i,j,k]/D[j,k]) 
                    #     #errtsne = max(D[j,k]/DTSNE[i,j,k],DTSNE[i,j,k]/D[j,k]) 
    
                    #     maxerror[i,0] = max(maxerror[i,0], errpca)
                    #     maxerror[i,1] = max(maxerror[i,1], errrp)
                    #     #maxerror[2] = max(maxerror[i,2], errtsne)
                        
                    #     averageerror[i,0] = averageerror[i,0] + errpca
                    #     averageerror[i,1] = averageerror[i,1] +  errrp
                    #     #averageerror[i,2] = averageerror[i,2] + errtsne
                        
        namePCA = f"DPCA{i}.txt"
        nameRP = f"DRP{i}.txt"
        nameEPCA = f"EPCA{i}.txt"
        nameERP = f"ERP{i}.txt"
        #nameMDS = f"DMDS{i}.txt"
        #nameEMDS = f"EMDS{i}.txt"
        
        with open(namePCA, 'w') as f:
            for row in DPCA[i]:
                # Convert each element to string and join with commas
                line = ",".join(map(str, row))
                f.write(line + "\n")
        with open(nameEPCA, 'w') as f:
            for row in EPCA[i]:
                # Convert each element to string and join with commas
                line = ",".join(map(str, row))
                f.write(line + "\n")
        with open(nameERP, 'w') as f:
            for row in ERP[i]:
                # Convert each element to string and join with commas
                line = ",".join(map(str, row))
                f.write(line + "\n")
        with open(nameRP, 'w') as f:
            for row in DRP[i]:
                # Convert each element to string and join with commas
                line = ",".join(map(str, row))
                f.write(line + "\n")
        
        #averageerror = averageerror/120
        flat_list = [num for row in ETSNE for num in row]

        if flat_list:
            total_avg = sum(flat_list) / len(flat_list)
            #total_max = a.any(max(flat_list)) 

            print("The overall average for MDS in ", component_counts[i], " dimensions  is: ", total_avg)
            #print("The maximum error for PCA in ", component_counts[i], " dimensions  is: ", total_max)            
            
        # flat_list = [num for row in ERP for num in row]

        # if flat_list:
        #     total_avg = sum(flat_list) / len(flat_list)
        #     #total_max = a.any(max(flat_list))
           
        #     print("The overall average for RP in ", component_counts[i], " dimensions  are: ", total_avg)
        #     #print("The maximum error for RP in ", component_counts[i], " dimensions  is: ", total_max)            

        
        #print("for dimensions: ", component_counts[i], " the average errors are ", averageerror[i], " and the max errors are", maxerror[i])
        
                    


    # # code to make the example figure in the paper
    # make_example_plot(n, m, freqs, t_range)

    # # Code to recreate the table in the paper
    # for i in range(5):
    #     # For the submission, we have included the gas_sensors dataset in its compressed form into the zip file.
    #     # So this should run completely out-of-the-box
    #     check_coreset('gas_sensors', n, m, freqs, t_range)
    # #     check_coreset('power_consumption', n, m, freqs, t_range)
    # #     check_coreset('metro', n, m, freqs, t_range)
    # #     check_coreset('drinking', n, m, freqs, t_range)
    # #     check_coreset('human_activity', n, m, freqs, t_range)
'''
