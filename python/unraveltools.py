#!/usr/bin/env python3

import os
import numpy as np
import argparse

def loadData(outdir):
    """
    Loads the arrays containing the simulation data in to arrays.

    string -> 
            { 
              "geometryIds" : <numpy array with event id and particle id for geometries> , 
              "geometries" : <numpy array with geometry data> , 
              "hitIds" : <numpy array with event id and particle id for hits> , 
              "hits" : <numpy array with hits>
            }
    """
    gid = np.load(os.path.join(outdir , "geometry_id.npy"))
    g = np.load(os.path.join(outdir , "geometry.npy"))
    hid = np.load(os.path.join(outdir , "hits_id.npy"))
    h = np.load(os.path.join(outdir , "hits.npy"))

    return {"geometryIds" : gid , "geometries" : g , "hitIds" : hid , "hits" : h}

def extractRandomChargedTrack(data , eventId = None , minHits = None):
    """
    Extracts a single charged track from the data.

        { 
          ... ,
          "geometryIds" : <numpy array with event id and particle id for geometries> , 
          "geometries" : <numpy array with geometry data> , 
          "hitIds" : <numpy array with event id and particle id for hits> , 
          "hits" : <numpy array with hits> ,
          ...
        } -> 
        { "geometry" : <numpy array with the geometry for chosen random track> ,
          "hits" : <numpy array with the hits>
        }

    """
    gid , g , hid , h = data["geometryIds"] , data["geometries"] , data["hitIds"] , data["hits"]

    where = None

    con = True
    while con:
        row = np.random.randint(g.shape[0])
         
        con = g[row , 0] == 0
        if(con):
            continue
        if(eventId is not None):
            con = con or gid[row , 0] != eventId
        if(con):
            continue
        if(minHits is not None):
            where = np.where((hid[: , 0] == gid[row , 0]) & (hid[: , 1] == gid[row , 1]))[0]
            con = con or where.shape[0] < minHits

    if(minHits is None):
        where = np.where((hid[: , 0] == gid[row , 0]) & (hid[: , 1] == gid[row , 1]))[0]

    return {"geometry" : g[row] , "hits" : h[where]} # , "hitsid" : hid[where]}

def extractEvent(data , eventId):
    """
    Extracts a single event.

        { 
          ... ,
          "geometryIds" : <numpy array with event id and particle id for geometries> , 
          "geometries" : <numpy array with geometry data> , 
          "hitIds" : <numpy array with event id and particle id for hits> , 
          "hits" : <numpy array with hits> ,
          ...
        } , <event number> -> 
        { "geometry" : <numpy array with the geometry for chosen random track> ,
          "hits" : <numpy array with the hits>
        }

    """
    gid , g , hid , h = data["geometryIds"] , data["geometries"] , data["hitIds"] , data["hits"]

    where = np.where(hid[: , 0] == eventId) 
    
    return {"hits" : h[where]}

def unravelWithParameters(rx , ry , nu , zbar , hits):
    """
    Performs unraveling

    rx , ry , nu , zbar , <numpy array with hits> -> <numpy array with unraveled hits> 
    """
    helixCenter = np.array([rx , ry])
    theta = -nu * (hits[: , 2] - zbar) / np.linalg.norm(hits[: , [0 , 1]] - helixCenter , axis = 1)
    rotN1 = np.array([np.cos(theta), -np.sin(theta), np.sin(theta), np.cos(theta)])
    rotN = np.transpose(rotN1).reshape((theta.shape[0] , 2 , 2))
    xyN = helixCenter + np.einsum('ijk,ik->ij' , rotN , hits[:, [0, 1]] - helixCenter)

    return np.append(xyN , hits[: , [2]] , axis = 1)

def getTrajectoryData(traj):
    """
    {... , "geometry" : <numpy array with track geometry> , ...} ->
    rx , ry , nu
    """
    rx , ry , nu = traj["geometry"][2:5]
    return rx , ry , nu 

def unravelFromTrajectory(zbar , traj , data):
    """
    zbar , 
    {... , "geometry" : <numpy array with track geometry> , ...} , 
    {... , "hits" : <numpy array with hits>} ->
    {"unraveledHits" : <numpy array with unraveled hits>}
    """
    rx , ry , nu = traj["geometry"][2:5]
    return {"unraveledHits" : unravelWithParameters(rx , ry , nu , zbar , data["hits"])}

def changeUnraveledCoordinates(rx , ry , unraveledhits):
    x = unraveledhits[: , 0]
    y = unraveledhits[: , 1]
    angles = np.arctan2(y - ry , x - rx) # see definition of arctan2
    distances = np.sqrt((x - rx) * (x - rx) + (y - ry) * (y - ry))
    travel = distances * angles

    return np.transpose(
            np.concatenate(
                [
                    distances.reshape((1 , distances.shape[0])) , 
                    travel.reshape((1 , travel.shape[0]))
                ] , axis = 0
                )
            )

if(__name__ == "__main__"):
    parser = argparse.ArgumentParser(description = "Test unraveltools_1 module.")
    parser.add_argument("input" , help = "Directory with the input data.")
    parser.add_argument("-r" , "--resolution" , help = "Diameter of peak column." , type = np.float64 , default =  0.00000009)
    parser.add_argument("-e" , "--event" , help = "Event number." , type = int , default =  10)
    parser.add_argument("-m" , "--min" , help = "Smallest number of hits." , type = int , default =  10)
    parser.add_argument("-b" , "--buffer" , help = "Buffer size." , type = int , default =  20)
    parser.add_argument("-t" , "--threshold" , help = "Threshold for peak in buffer." , type = int , default =  5)
    parser.add_argument("-p" , "--parameters" , help = "Parameters for unraveling xc , yc , nu." , type = np.float64 , nargs = 3)
    parser.add_argument("-d" , "--dparameters" , help = "Parameters for unraveling dxc , dyc , dnu." , type = np.float64 , nargs = 3)

    args = parser.parse_args()

    print("-- using parameters")
    print("   using event : " , args.event)
    print("   taking track with at leat this number of hits : " , args.min)
    print("   using buffer size : " , args.buffer)
    print("   a peak is estimated to be in the buffer if the counts are over this number : " , args.threshold)

    # load_data:
    data = loadData(args.input)

    # take random charged track from event with at least 10 hits:
    t = extractRandomChargedTrack(data , eventId = args.event , minHits = args.min)

    # get helix parameters from track
    cx , cy , nu = getTrajectoryData(t)
    if(args.dparameters is not None):
        cx += args.dparameters[0]
        cy += args.dparameters[1]
        nu += args.dparameters[2]
    elif(args.parameters is not None):
        cx , cy , nu = args.parameters

    # zbar and peak position after unraveling
    tzbar = t["hits"][3 , 2]
    tx = t["hits"][3 , 0]
    ty = t["hits"][3 , 1]

    print("-- chosing zbar from hits so that the peak position is easy to calculate")
    print("   chosen zbar : " , tzbar)

    # extract event 10
    event = extractEvent(data , args.event)

    # unravel trajectory
    unraveledt = unravelWithParameters(cx , cy , nu , tzbar , t["hits"])

    meantx , meanty = unraveledt[: , 0].mean() , unraveledt[: , 1].mean()
    normt = np.linalg.norm(unraveledt[: , 0:2] - [meantx , meanty] , axis = 1)
    print("-- for selected track after unraveling")
    print("   mean distance from expected peak : " , normt.mean())
    print("   standard deviation of distance from expected peak : " , normt.std())
    print("   min distance from expected peak : " , normt.min())
    print("   max distance from expected peak : " , normt.max())

    # unraveling event
    unraveled = unravelWithParameters(cx , cy , nu , tzbar , event["hits"])

    xdata = unraveled[: , 0]
    ydata = unraveled[: , 1]
    
    xdata_argsort = xdata.argsort().flatten()
    
    xdatasorted = xdata[xdata_argsort]
    ydatasorted = ydata[xdata_argsort]

    print("-- estimating position of peak, searching along x axis")
    foundx = None
    foundy = None 
    for i in range(0 , xdatasorted.shape[0] - args.buffer): # TODO - replace this loop with numpy methods
        # assume that currentx , currenty is part of the peak
        currentx = xdatasorted[i]
        currenty = ydatasorted[i]

        xbuffer = np.abs(xdatasorted[i : i + args.buffer] - currentx)
        ybuffer = np.abs(ydatasorted[i : i + args.buffer] - currenty)
        
        xwhere = np.argwhere(xbuffer < args.resolution).flatten()
        ywhere = np.argwhere(ybuffer < args.resolution).flatten()

        where = np.intersect1d(xwhere , ywhere)
        
        if(where.shape[0] > args.threshold):
            foundx = currentx
            foundy = currenty
            break

    print("   peak position along x : " , foundx)
    print("   expected position along x : " , tx)
    print("   peak position along y : " , foundy)
    print("   expected position along y : " , ty)

    ydata_argsort = ydata.argsort().flatten()
    
    ydatasorted = ydata[ydata_argsort]
    xdatasorted = xdata[ydata_argsort]

    print("-- estimating position of peak, searching along y axis")
    foundx = None
    foundy = None 
    for i in range(0 , ydatasorted.shape[0] - args.buffer): # TODO - replace this loop with numpy methods
        # assume that currentx , currenty is part of the peak
        currentx = xdatasorted[i]
        currenty = ydatasorted[i]

        xbuffer = np.abs(xdatasorted[i : i + args.buffer] - currentx)
        ybuffer = np.abs(ydatasorted[i : i + args.buffer] - currenty)
        
        xwhere = np.argwhere(xbuffer < args.resolution).flatten()
        ywhere = np.argwhere(ybuffer < args.resolution).flatten()

        where = np.intersect1d(xwhere , ywhere)
        
        if(where.shape[0] > args.threshold):
            foundx = currentx
            foundy = currenty
            break

    print("   peak position along x : " , foundx)
    print("   expected position along x : " , tx)
    print("   peak position along y : " , foundy)
    print("   expected position along y : " , ty)

