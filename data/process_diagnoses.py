"""
This script sorts the 'diagnoses.csv' file from the MIMIC-III Clinical Database so that it goes in order of increasing patient id. We will also filter the file to include only the columns we need.

The diagnoses.csv file is PHI - please be careful when working with the outputs of this script!
"""

# imports
import numpy as np
import pandas as pd

input_name = 'diagnoses/diagnoses.csv'
output_name = 'diagnoses/diagnoses_processed.csv'

def sort_diagnoses(input_name, output_name):
    data = pd.read_csv(input_name)
    cols_to_keep = ['SUBJECT_ID', 'HADM_ID', 'ICD9_CODE']

    # filter to only include the desired columns
    data = data[cols_to_keep]

    # convert the HADM ID to numeric format
    data['HADM_ID'] = data['HADM_ID'].astype(int)

    # sort by subject ID
    data = data.sort_values(by = 'HADM_ID', ascending = True).reset_index(drop = True)

    # delete all rows where the ICD9_CODE is na
    data = data[~data['ICD9_CODE'].isna()]

    # save the data frame
    data.to_csv(output_name, index = False)

sort_diagnoses(input_name, output_name)
