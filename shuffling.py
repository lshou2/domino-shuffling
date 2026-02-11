#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Domino shuffling on the weighted Aztec diamond, using the method of 
[1] É. Janvresse, T. de la Rue, and Y. Velenik, A Note on Domino Shuffling,
Electron. J. Combin. 13 (2006), no. 1, R30, https://doi.org/10.37236/1056 
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

from numba import jit

def matcoords(n, x, y):
    '''
    Given (x,y) lattice coordinates, return matrix coordinate
    '''
    rowlength = 2*n
    if 0<=x<rowlength and 0<=y<rowlength:
        return x + rowlength * y
    raise ValueError
    return 1

def matcoords_inverse(n, matcoord):
    '''Given matrix function coords, return (x,y) lattice coordinates'''
    rowlength = 2*n
    return matcoord % rowlength , matcoord // rowlength


#%% Domino shuffling

@jit
def activefaces(n: int, k: int):
    '''
    Return array of the coordinates [x,y] of the bottom left corners of the
    active faces for A_k
    '''
    num_activefaces = k**2
    fc_list = np.zeros((num_activefaces,2), dtype=np.int16)
    radius = k-1    
    centerl = n-1 # bottom left coordinates for center square
    af_counter = 0 # active face counter
    for y in range(centerl - radius, centerl+1):
        i = y - (centerl - radius) # 0 to start
        for x in range(centerl-i, centerl+i+1, 2):
            fc_list[af_counter,0] = x
            fc_list[af_counter,1] = y
            af_counter += 1
    for y in range(centerl + 1, centerl + radius+1):
        i = centerl+radius - y # radius-1 -> 0
        for x in range(centerl-i, centerl+i+1, 2):
            fc_list[af_counter,0] = x
            fc_list[af_counter,1] = y
            af_counter += 1
    return fc_list

@jit
def matcoords_jit(n: int, x: int, y: int) -> int:
    '''
    Given (x,y) lattice coordinates,return matrix index for that coordinate.
    
    This indexes all coordinates in a (2n)x(2n) box, not just those in the
    Aztec diamond. 
    (could be changed to only index coordinates in the Aztec diamond)
    '''
    rowlength = 2*n
    return x + rowlength * y


@jit
def change_val(val: int, arr, replacement=-1):
    '''
    Replace the first occurance of the integer value 'val' in array 'arr'
    with 'replacement'
    '''
    index = np.where(arr==val)[0]
    if len(index) == 0:
        print('Error, value not found in array')
        print(val, arr)
        raise IndexError
    arr[index[0]] = replacement
    return arr

@jit 
def generate_aztec_covering(n: int):
    '''
    Return a 4 column array describing a random dimer covering of the 
    unweighted Aztec diamond of order n. Uses the method of
    [1] https://doi.org/10.37236/1056 
    
    The row index is the matrix index of a lattice point (x,y) (according to 'matcoords_jit')
    The columns indicate all paired vertices. -1 indicates no pair, \ge 0
    integer is the matrix index of the partner vertex. There should always be
    3 -1s and 1 \ge 0 entry, but they are not necessarily sorted.
    '''
    rowlength = 2*n
    mat = np.full((rowlength**2, 4), -1, dtype=np.int32)
    # -1 is used to indicate no edge
    
    for k in range(1, n+1):
        activefacelist = activefaces(n,k)
        
        # loop through active faces
        for face_index in range(np.shape(activefacelist)[0]): 
        
            # get matrix index for the bottom left corner of the face
            coords = activefacelist[face_index,:] 
            afx, afy = coords[0], coords[1]
            
            # matrix indices for all 4 corners of the face
            v1 = matcoords_jit(n, afx, afy) # bottom left
            v2 = matcoords_jit(n, afx+1, afy) # bottom right
            v3 = matcoords_jit(n, afx+1, afy+1) # top right
            v4 = matcoords_jit(n, afx, afy+1) # top left
            
            # identify which edges (right,left,top,bottom) are present
            rightval = 1 if v3 in mat[v2,:] else 0
            leftval = 1 if v4 in mat[v1,:] else 0
            topval = 1 if v3 in mat[v4,:] else 0
            botval = 1 if v2 in mat[v1,:] else 0
            
            #print(coords, rightval,leftval,topval,botval, v1,v2,v3,v4)
            if rightval == 1 and leftval == 1:
                # remove all edges
                mat[v3, :] = change_val(v2, mat[v3, :])
                mat[v4, :] = change_val(v1, mat[v4, :])
                mat[v2, :] = change_val(v3, mat[v2, :])
                mat[v1, :] = change_val(v4, mat[v1, :])
            elif rightval == 1 and leftval == 0:
                # remove right edge
                mat[v2, :] = change_val(v3, mat[v2, :])
                mat[v3, :] = change_val(v2, mat[v3, :])
                # add left edge
                mat[v1, :] = change_val(-1, mat[v1,:], v4)
                mat[v4, :] = change_val(-1, mat[v4,:], v1)
            elif rightval == 0 and leftval == 1: # add right edge, remove bottom edge
                mat[v1, :] = change_val(v4, mat[v1, :])
                mat[v4, :] = change_val(v1, mat[v4, :])
                mat[v2, :] = change_val(-1, mat[v2,:],v3)
                mat[v3, :] = change_val(-1, mat[v3,:],v2)

            elif topval == 1 and botval == 1: # remove all edges
                mat[v3,:] = change_val(v4, mat[v3, :])
                mat[v4,:] = change_val(v3, mat[v4, :])
                mat[v1,:] = change_val(v2, mat[v1, :])
                mat[v2,:] = change_val(v1, mat[v2, :])
            elif topval == 1 and botval == 0: # remove top edge, add bottom edge
                mat[v3,:] = change_val(v4, mat[v3, :])
                mat[v4,:] = change_val(v3, mat[v4, :])
                mat[v1,:] = change_val(-1, mat[v1,:], v2)
                mat[v2,:] = change_val(-1, mat[v2,:], v1)
            elif topval == 0 and botval == 1: # remove bottom edge, add top edge
                mat[v1,:] = change_val(v2, mat[v1, :])
                mat[v2,:] = change_val(v1, mat[v2, :])
                mat[v3,:] = change_val(-1, mat[v3,:], v4)
                mat[v4,:] = change_val(-1, mat[v4,:],v3)
                
            else: # all zero / no edges present
                randomval = np.random.random()
                if randomval > 0.5:
                    mat[v1,:] = change_val(-1, mat[v1,:], v4)
                    mat[v4,:] = change_val(-1, mat[v4,:], v1)
                    mat[v2,:] = change_val(-1, mat[v2,:], v3)
                    mat[v3,:] = change_val(-1, mat[v3,:], v2)
                else:
                    mat[v1,:] = change_val(-1, mat[v1,:], v2)
                    mat[v2,:] = change_val(-1, mat[v2,:], v1)
                    mat[v3,:] = change_val(-1, mat[v3,:], v4)
                    mat[v4,:] = change_val(-1, mat[v4,:], v3)

    return mat

def plot_covering(n, pairmat, axes=False, savename='', elength=.505, \
                   ewscale=110., rowcolor_per=1, colcolor_per=1, col2x3=False):
    '''
    Plot the dimer covering described by 'pairmat', e.g. 'pairmat' can be
    the (2n)^2 x 4 array output from 'generate_aztec_covering' (unweighted)
    or 'generate_aztec_weighted'
    
    INPUT:
        n: system size
        pairmat: (2n)^2 x 4 array describing the dimer covering
        axes: whether to plot axes or not
        savename: filename for saving the plot
        elength: how far to extend the dimer to make it a domino. 
                 Set to 0 for drawing edges, ~0.4 or 0.505 for dominos
        ewscale: width of the edges/dimers/dominos drawn. 
                 Set to a smaller number to draw edges instead of dominos
        rowcolor_per: periodicity for dimer colors
        colcolor_per: periodicity for dimer colors
        col2x3: periodic colors for 2x3 domain
    '''
    rowlength = 2*n
    
    fig, ax = plt.subplots()
    
    # put the dimer pairing index (positive entry) into the last column
    pairmat.sort(axis=1)
    # check that each row is assigned at most one positive entry
    # (checks that other columns are all -1s)
    assert np.sum(pairmat[:,-2]) == -np.shape(pairmat)[0]
    assert np.sum(pairmat[:,0]) == -np.shape(pairmat)[0]
    
    edge_colors = [] # list of colors for the dimers
    # color options
    greenlist = ['lime', 'greenyellow', 'darkgreen']
    redlist = ['r', 'plum', 'darkred']
    bluelist = ['b', 'lightblue', 'navy',]
    yellowlist = ['gold',  'bisque', 'yellow']
    
    a = 2
    b = 3
    hpattern = [1,a, 1,a, 1,1, 1,b, 1,b, 1,1] # color pattern for 2x3

    edgewidth = ewscale / n # width of the edges/dimers/dominos drawn
    line_segments = [] # list of all edges to plot
    for x in range(rowlength):
        for y in range(rowlength):
            
            for neighbor in [(x+1,y), (x,y+1)]:
                if 0 <= neighbor[0] < rowlength and 0 <= neighbor[1] < rowlength:
                    if pairmat[matcoords(n,x,y),-1] == matcoords(n,*neighbor):
                        diff = (neighbor[0] - x, neighbor[1] - y)
                        if diff == (1,0):
                            extended_coords = [(x-elength,y), (neighbor[0]+elength,neighbor[1])]
                            # coordinates to draw (extended by 'elength' in both directions)
                            colindex = (x+1) % rowcolor_per
                            if col2x3:
                                colindex = hpattern[(y + (5*x))%12] - 1
                            if (x+y)%2 == 0:
                                edge_colors.append(greenlist[colindex])
                            else:
                                edge_colors.append(redlist[colindex])
                        else: # diff=(0,1)
                            extended_coords = [(x,y-elength), (neighbor[0], neighbor[1]+elength)]
                            
                            colindex =  (y+1) % colcolor_per
                            if (x+y)%2 == 0:
                                edge_colors.append(bluelist[colindex])
                            else:
                                edge_colors.append(yellowlist[colindex])
                                
                        line_segments.append(extended_coords)


    # DRAW
    shift = 1
    ax.set_xlim(-shift, rowlength-1+shift)
    ax.set_ylim(-shift, rowlength-1+shift)
    ax = plt.gca()
    ax.set_aspect('equal', adjustable='box')

    # draw edges
    line_collection = LineCollection(line_segments, colors=edge_colors, linewidths=edgewidth)
    ax.add_collection(line_collection)
    
    if axes == False:
        plt.axis('off')
    
    if savename != '':
        plt.savefig(savename, bbox_inches='tight')    
        
    plt.show()
    return 0


#%% Weight functions

@jit
def weights(n, weightmatrix):
    '''
    INPUT:
        'n': radius of the Aztec diamond
        'weightmatrix': a (2n)^2 x 2 array listing the edge weights for 
                        the edges to the right and above the vertex corresponding
                        to the row number. This includes vertices/weights for
                        a (2n)x(2n) square grid which includes things not in
                        the Aztec diamond, which are then ignored.
    
    OUTPUT:
        a (2n)^2 x 2n array giving the edge weights for all steps of the 
        shuffling algorithm. The first 2 columns are for A_n, the next 2 for
        A_{n-1}, and so on until the last 2 columns which are the edge weights
        for A_1 which is a single square face.
    '''
    rowlength = 2*n
    
    allweights = np.zeros((rowlength**2, 2*n), dtype=np.float64)
    allweights[:, :2] = weightmatrix # initialize the first two columns
    
    # loop through the A_{n-k}'s
    for k in range(1, n):
        col1 = 2*k
        col2 = 2*k+1 # the columns for the weights of A_{n-k}. 
                     # 1st col, 2nd col = weight for right edge, then weight for up edge
        
        # the columns for A_{n-k+1}
        prevcol1 = 2*(k-1)
        prevcol2 = 2*(k-1)+1 
        
        # loop through active faces
        for face in activefaces(n, n-k+1):
            # coordinates of 3 corners, bottom left, bottom right, top left
            bl_coords = matcoords_jit(n, face[0], face[1])
            br_coords = matcoords_jit(n, face[0]+1, face[1])
            tl_coords = matcoords_jit(n, face[0], face[1]+1)
            # DP_k(F)
            gamma = allweights[bl_coords, prevcol1]
            delta = allweights[bl_coords, prevcol2]
            beta = allweights[br_coords, prevcol2]
            alpha = allweights[tl_coords, prevcol1]
            dpk = alpha * gamma + delta * beta
            
            # write the weights for A_{n-k}
            allweights[bl_coords, col1] = alpha / dpk
            allweights[bl_coords, col2] = beta / dpk
            allweights[br_coords, col2] = delta / dpk
            allweights[tl_coords, col1] = gamma / dpk
            
    return allweights

@jit
def weights_uniform(n: int):
    '''
    (2n)^2 x 2 array for the uniform weight matrix (all 1s)
    '''
    return np.full(((2*n)**2, 2), 1., dtype=np.float64)

@jit
def weights_2per(n: int, a: float):
    '''
    (2n)^2 x 2 array for the weight matrix for 2x2 periodic weights, 
    given by face weights 1 and a.
    '''
    rowlength = 2*n
    weights = np.full((rowlength**2, 2), 1., dtype=np.float64)
    for x in range(rowlength):
        for y in range(rowlength):
            coord = matcoords_jit(n, x, y)
            weights[coord, 0] = a if x%2==0 else 1 # horizontal
            weights[coord, 1] = a if y%2==0 else 1 # vertical
            
    return weights

@jit
def weights_hweight(n: int, a: float):
    '''Weight matrix where horizontal edges have weight a'''
    rowlength = 2*n
    weights = np.full((rowlength**2, 2), 1., dtype=np.float64)
    for x in range(rowlength):
        for y in range(rowlength):
            coord = matcoords_jit(n, x, y)
            weights[coord, 0] = a  # horizontal            
    return weights

@jit
def weights_2x3per(n: int, a: float): # a=.3
    '''
    Weight matrix for 2x3 periodic domain, weights pattern from
    https://arxiv.org/pdf/1911.01250v2 Fig.4
    https://arxiv.org/pdf/2508.04938v2 Fig.4
    '''
    rowlength = 2*n
    weights = np.full((rowlength**2, 2), 1., dtype=np.float64)
    hpattern = [1,a, 1,a, 1,1, 1,1/a, 1,1/a, 1,1]
    for x in range(rowlength):
        for y in range(rowlength):
            coord = matcoords_jit(n, x, y)
            weights[coord, 0] = hpattern[(y + (5*x))%12]
            weights[coord, 1] = 1
            
    return weights


@jit 
def generate_aztec_weighted(n: int, allweights: np.array):
    '''
    Return a (2n)^2x4 array describing a random dimer covering of the 
    WEIGHTED Aztec diamond of order n.
    
    The row index is the matrix index of a lattice point (x,y) (according to 'matcoords_jit')
    The columns indicate all paired vertices. -1 indicates no pair, \ge 0
    integer is the matrix index of the partner vertex. There should always be
    3 -1s and 1 \ge 0 entry for entries within the Aztec diamond, and all 4
    entries = -1 for entries outside the Aztec diamond.
    
    The entries are not necessarily sorted.
    '''
    rowlength = 2*n
    mat = np.full((rowlength**2, 4), -1, dtype=np.int32)
    # -1 is used to indicate no edge
    
    for k in range(1, n+1):
        activefacelist = activefaces(n,k)
        
        # loop through active faces
        for face_index in range(np.shape(activefacelist)[0]):
            
            # get matrix index for the bottom left corner of the face
            coords = activefacelist[face_index,:]
            afx, afy = coords[0], coords[1]
            
            # matrix indices for all 4 corners of the face
            v1 = matcoords_jit(n, afx, afy) # bottom left
            v2 = matcoords_jit(n, afx+1, afy) # bottom right
            v3 = matcoords_jit(n, afx+1, afy+1) # top right
            v4 = matcoords_jit(n, afx, afy+1) # top left
            
            # identify which edges (right,left,top,bottom) are present
            rightval = 1 if v3 in mat[v2,:] else 0
            leftval = 1 if v4 in mat[v1,:] else 0
            topval = 1 if v3 in mat[v4,:] else 0
            botval = 1 if v2 in mat[v1,:] else 0
            
            if rightval == 1 and leftval == 1:
                # remove all edges
                mat[v3, :] = change_val(v2, mat[v3, :])
                mat[v4, :] = change_val(v1, mat[v4, :])
                mat[v2, :] = change_val(v3, mat[v2, :])
                mat[v1, :] = change_val(v4, mat[v1, :])
            elif rightval == 1 and leftval == 0:
                # remove right edge
                mat[v2, :] = change_val(v3, mat[v2, :])
                mat[v3, :] = change_val(v2, mat[v3, :])
                # add left edge
                mat[v1, :] = change_val(-1, mat[v1,:], v4)
                mat[v4, :] = change_val(-1, mat[v4,:], v1)
            elif rightval == 0 and leftval == 1: # remove left edge, add right edge
                mat[v1, :] = change_val(v4, mat[v1, :])
                mat[v4, :] = change_val(v1, mat[v4, :])
                mat[v2, :] = change_val(-1, mat[v2,:],v3)
                mat[v3, :] = change_val(-1, mat[v3,:],v2)

            elif topval == 1 and botval == 1: # remove all edges
                mat[v3,:] = change_val(v4, mat[v3, :])
                mat[v4,:] = change_val(v3, mat[v4, :])
                mat[v1,:] = change_val(v2, mat[v1, :])
                mat[v2,:] = change_val(v1, mat[v2, :])
            elif topval == 1 and botval == 0: # remove top edge, add bottom edge
                mat[v3,:] = change_val(v4, mat[v3, :])
                mat[v4,:] = change_val(v3, mat[v4, :])
                mat[v1,:] = change_val(-1, mat[v1,:], v2)
                mat[v2,:] = change_val(-1, mat[v2,:], v1)
            elif topval == 0 and botval == 1: # remove bottom edge, add top edge
                mat[v1,:] = change_val(v2, mat[v1, :])
                mat[v2,:] = change_val(v1, mat[v2, :])
                mat[v3,:] = change_val(-1, mat[v3,:], v4)
                mat[v4,:] = change_val(-1, mat[v4,:],v3)
                
            else: # all zero / no edges present
                # get the weights for this face
                col1 = 2*(n-k)
                col2 = 2*(n-k) + 1
                gamma = allweights[v1, col1]
                delta = allweights[v1, col2]
                alpha = allweights[v4, col1]
                beta = allweights[v2, col2]
                #assert min(gamma,delta,alpha,beta) > 0, min(gamma,delta,alpha,beta)
                if max(gamma,delta,alpha,beta) < 10**-14: 
                    print(max(gamma,delta,alpha,beta))
                    print('zero?')
                
                # unnormalized probabilities for generating 2 horizontal dimers
                # vs 2 vertical dimers
                hor_prob = alpha * gamma
                vert_prob = beta * delta
                
                randomval = np.random.random()
                if randomval < vert_prob / (hor_prob + vert_prob): # vertical
                    mat[v1,:] = change_val(-1, mat[v1,:], v4)
                    mat[v4,:] = change_val(-1, mat[v4,:], v1)
                    mat[v2,:] = change_val(-1, mat[v2,:], v3)
                    mat[v3,:] = change_val(-1, mat[v3,:], v2)
                else: # horizontal
                    mat[v1,:] = change_val(-1, mat[v1,:], v2)
                    mat[v2,:] = change_val(-1, mat[v2,:], v1)
                    mat[v3,:] = change_val(-1, mat[v3,:], v4)
                    mat[v4,:] = change_val(-1, mat[v4,:], v3)
        
    return mat




#%% Double-dimer coverings

def adjmat_2coverings(pairmat, pairmat2):
    '''
    Given two dimer coverings described by 'pairmat' and 'pairmat2'
    (e.g. from output of 'generate_aztec_weighted'), 
    return a single matrix 'adjmat' which is the same size as 'pairmat' and
    records edges from both dimer coverings.
    '''
    
    # put the dimer pairing index (positive entry) into the last column
    pairmat.sort(axis=1)
    pairmat2.sort(axis=1)
    # check that each row is assigned at most one positive entry
    # (checks that other columns are all -1s)
    for mat in [pairmat, pairmat2]:
        assert np.sum(mat[:,-2]) == -np.shape(mat)[0]
        assert np.sum(mat[:,0]) == -np.shape(mat)[0]
    
    adjmat = np.copy(pairmat)
    adjmat[:,-2] = pairmat2[:,-1] # combine pairmat and pairmat2 into 1 array,
                                # last column is pairmat, 2nd to last pairmat2 values
    return adjmat

def draw_doublecovering(n, adjmat, show_dup=False, elength=0,\
                 rowcolor_per=1, colcolor_per=1, col2x3=False):
    '''
    Return list of line segments and edge colors for the double-dimer covering
    described by 'adjmat' (e.g. output from 'adjmat_2coverings') 
    
    INPUT:
        n: system size
        adjmat: array (e.g. output from 'adjmat_2coverings') describing the 2
                coverings
        show_dup: whether to draw double edges or not
        elength: how far to extend the dimer to make it a domino. 
                 Set to 0 for drawing edges.
        rowcolor_per, colcolor_per, col2x3: for color patterns
    '''
    rowlength = 2*n
    
    edge_colors = [] # list of colors for the dimers
    # color options
    greenlist = ['lime', 'greenyellow', 'darkgreen']
    redlist = ['r', 'plum', 'darkred']
    bluelist = ['b', 'lightblue', 'navy',]
    yellowlist = ['gold',  'bisque', 'yellow']
    
    a = 2
    b = 3
    hpattern = [1,a, 1,a, 1,1, 1,b, 1,b, 1,1] # color pattern for 2x3

    line_segments = [] # list of all edges to plot
    for x in range(rowlength):
        for y in range(rowlength):
            
            # if show_dup=False, skip drawing when the edges are the same in both coverings
            if show_dup==True or adjmat[matcoords(n,x,y),-1] != adjmat[matcoords(n,x,y),-2]:
            
                for nmatcoord in adjmat[matcoords(n,x,y),-2:]:
                    neighbor = matcoords_inverse(n, nmatcoord)

                    # only draw neighbors to the right and top (to avoid duplicate edges)
                    diff = (neighbor[0] - x, neighbor[1] - y)
                    if diff == (1,0):
                        extended_coords = [(x-elength,y), (neighbor[0]+elength,neighbor[1])]
                        # coordinates to draw (extended by 'elength' in both directions)
                        colindex = (x+1) % rowcolor_per
                        if col2x3:
                            colindex = hpattern[(y + (5*x))%12] - 1
                        if (x+y)%2 == 0:
                            edge_colors.append(greenlist[colindex])
                        else:
                            edge_colors.append(redlist[colindex])
                        line_segments.append(extended_coords)

                    elif diff == (0,1): 
                        extended_coords = [(x,y-elength), (neighbor[0], neighbor[1]+elength)]
                        
                        colindex =  (y+1) % colcolor_per
                        if (x+y)%2 == 0:
                            edge_colors.append(bluelist[colindex])
                        else:
                            edge_colors.append(yellowlist[colindex])
                    
                        line_segments.append(extended_coords)

    return line_segments, edge_colors


def plot_doublecovering(n, pairmat, pairmat2, axes=False, savename='', elength=0, \
                   ewscale=50., colors=False, show_dup=False):
    '''
    Plot double-dimer covering corresponding to the two coverings in 'pairmat'
    and 'pairmat2'
    
    INPUT:
        n: system size
        pairmat: dimer covering described by (2n)^2 x 4 array, e.g.output from 
                'generate_aztec_covering' or 'generate_aztec_weighted'
        pairmat: 2nd dimer covering described by (2n)^2 x 4 array
        axes: whether to plot axes
        savename: filename to save plot to
        elength: how far to extend the dimer to make it a domino. 
                 Set to 0 for drawing edges.
        ewscale: width of the edges/dimers/dominos drawn. 
                 Set to a smaller number to draw edges instead of dominos.
        colors: If True, will use red/green/blue/yellow coloring.
                If False, will plot all edges in black.
        show_dup: whether to draw double edges or not
    '''
    ls, ec = draw_doublecovering(n, adjmat_2coverings(pairmat, pairmat2), \
              show_dup, elength, rowcolor_per=1, colcolor_per=1, col2x3=False)

    if colors == False:
        ec = len(ls)*['k']

    rowlength = 2*n
    
    fig, ax = plt.subplots()

    # DRAW
    shift = 1
    ax.set_xlim(-shift, rowlength-1+shift)
    ax.set_ylim(-shift, rowlength-1+shift)
    ax.set_aspect('equal', adjustable='box')

    edgewidth = ewscale / n # width of the edges/dimers/dominos drawn

    # draw edges
    line_collection1 = LineCollection(ls, colors=ec, linewidths=edgewidth)
    ax.add_collection(line_collection1)
    
    
    if axes == False:
        plt.axis('off')
    
    if savename != '':
        plt.savefig(savename, bbox_inches='tight')    
        
    plt.show()
        
    return 0

