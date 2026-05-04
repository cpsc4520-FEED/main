"""
This script sorts the 'admissions.csv' file from the MIMIC-III Clinical Database so that it goes in order of increasing patient id. We will also filter the file to include only the columns we need.
"""

# imports
import numpy as np
import pandas as pd

input_name = 'diagnoses/admissions.csv'
output_name = 'diagnoses/admissions_processed.csv'

def sort_admissions(input_name, output_name):
    data = pd.read_csv(input_name)
    cols_to_keep = ['SUBJECT_ID', 'ADMITTIME', 'DISCHTIME', 'HADM_ID']

    # filter to only include the desired columns
    data = data[cols_to_keep]

    # convert the subject ID to numeric format
    data['SUBJECT_ID'] = data['SUBJECT_ID'].astype(int)

    # sort by subject ID
    data = data.sort_values(by = 'SUBJECT_ID', ascending = True).reset_index(drop = True)

    # save the data frame
    data.to_csv(output_name, index = False)

sort_admissions(input_name, output_name)
