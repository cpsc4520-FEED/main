"""
The simplest possible embedding; a baseline for each of our other embedding methods.

Rather than doing generation/classification on the raw data, we will treat each data point as a vector of its components along the top K PCA vectors of the entire dataset.
"""

### PART 0: SETUP PARAMETERS
frequency = 25 # using full frequency here
length = 60 # 1-minute scans
n_scans = 100 # restrict number of scans used if looking for a quick run, otherwise don't use this parameter

