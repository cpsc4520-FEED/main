"""
This script downloads IP scans from the MIMIC-III Waveform Database Matched Subset, found at
https://physionet.org/content/mimic3wdb-matched/1.0

Due to the large size of the dataset (over 2 TB), this script downloads patient files on at a time, processes and filters them, and then saves them in compressed .npy format.
"""

# imports
import numpy as np
import pandas as pd
import wfdb # "Wavefunction Database" helper tool, available from pip
import os
import subprocess
import time
from collections import Counter

class mimic_dataset:
    # a class that allows us to download the MIMIC-III matched data set with diagnosis labels from the MIMIC-III Clinical dataset
    def __init__(self, out_fs = 125, max_records_per_stay = float('inf'), max_num_records = float('inf'), 
                min_scan_length = 0, max_scan_length = float('inf'), min_clean_scan_length = float('inf'), local_headers = True, 
                keep_old = True, last_patient_recorded = None):
        """
        Initialize information about the database. Parameters:
        out_fs (float): the frequency we will cast to. The default frequency is 125 Hz, but it may make sense to decrease this to reduce storage space (and ultimately, the number of parameters in our generative model)
        max_records_per_stay: the maximum number of records we are willing to store for a single patient in a single hospital stay. 
        max_num_records (int): the total maximum number of records we are willing to store (we will probably only use this parameter on our own devices, to generate miniature datasets for personal experimentation). 
        min_scan_length (float): the minimum length a scan needs to be for us to store it. Units of seconds.
        max_scan_length (float): we will truncate scans if they go beyong this length. Units of seconds.
        min_clean_scan_length (float): we will discard a scan if it shorter than this length after cleaning.
        local_headers (bool): Whether or not to use headers from a local directory (only use this if you have successfully downloaded them all)
        keep_old (bool): If True, we keep all the scans currently in the directory and add new ones. If False, we start from scratch.
        last_patient_recorded (int): Ignore all patients with id less than this id (we have already saved them). Only used if keep_old = True.
        """
        # save user-defined variables
        self.out_fs = out_fs
        self.max_records_per_stay = max_records_per_stay
        self.max_num_records = max_num_records
        self.min_scan_length = min_scan_length
        self.max_scan_length = max_scan_length
        self.min_clean_scan_length = min_clean_scan_length
        self.local_headers = local_headers
        self.keep_old = keep_old
        self.last_patient_recorded = last_patient_recorded

        self.database_name = 'mimic3wdb-matched/1.0'
        # where we want to save this data
        self.out_dir = 'mimic'
        # and where to put the scans within the output
        self.scan_dir = os.path.join(self.out_dir, 'scans')
        # record where we have header files stored
        self.header_dir = 'headers'

        # get list of all patients in the dataset
        # if we are using locally downloaded headers, only look within the headers we have downloaded
        if self.local_headers:
            self.patient_dirs = []
            for dir in os.listdir(self.header_dir):
                for subdir in os.listdir(os.path.join(self.header_dir, dir)):
                    self.patient_dirs.append(os.path.join(dir, subdir))
        else:
            self.patient_dirs = wfdb.get_record_list(self.database_name)

        # read in the patient diagnoses file
        self.diagnoses = pd.read_csv('diagnoses/diagnoses_processed.csv')

        # read in the patient admissions file 
        self.admissions = pd.read_csv('diagnoses/admissions_processed.csv')

        # create an array where we can store the scan numbers
        self.scan_number = 1

        # where to save the key
        self.key_path = os.path.join(self.out_dir, 'key.csv')
        
        # where to save the params file
        self.params_path = os.path.join(self.out_dir, 'params.csv')
        
        # if we are keeping old files, let's make sure we know which ones they are!
        if keep_old:
            # load previously stored files
            key_df = pd.read_csv(self.key_path)
            # get a list of patients whose files we have already stored
            patients_column = key_df['patient'].to_numpy()
            self.patients_to_skip = set(patients_column)
            # bump the scan number up to account for the records we have already saved
            self.scan_number = max(key_df['scan_number']) + 1

        #otherwise, clean out the folders so we can start fresh
        else:
            # delete past params file
            if os.path.exists(self.params_path):
                os.remove(self.params_path)

            # delete past key file
            if os.path.exists(self.key_path):
                os.remove(self.key_path)

            # delete scans file
            for scan in os.listdir(self.scan_dir):
                os.remove(os.path.join(self.scan_dir, scan))
     
            # write the first line of the key (header)
            with open(self.key_path, 'w') as f:
                f.write('scan_number,scan_time,HADM,patient,ICD9\n')

            # write the params file
            with open(self.params_path, 'w') as f:
                f.write('out_fs,max_records_per_stay,max_num_records,min_scan_length,max_scan_length\n')
                params = [self.out_fs, self.max_records_per_stay, self.max_num_records, self.min_scan_length, self.max_scan_length]
                # make these strings so they can be written to the file
                params = [str(param) for param in params]
                f.write(','.join(params))

    def interpolate_array(self, in_array, in_fs, out_fs):
        """
        A helper function which interpolates a time series from one desired frequency to another desired frequency. We will use this to reduce the frequency of IP scans in order to save space. Parameters:
        in_array (Array(float)): The array we want to resize.
        in_fs (float): The frequency with which 'in_array' was sampled.
        out_fs (float): The frequency we want to resize it to.
        """
        # get lengths of input and output arrays
        in_len = len(in_array)
        out_len = int(in_len * (out_fs / in_fs))

        # get indices of the input array, and indices to interpolate to for the output array
        in_idx = np.arange(in_len)
        out_idx = np.linspace(0, in_len - 1, out_len)

        # return interpolate array
        return np.interp(out_idx, in_idx, in_array)

    def get_patient_hadm(self, patient_id, scan_time):
        """
        A function which uses the "admissions.csv" file from the MIMIC-III clinical database to get the hospital admission ID ('HADM') associated with a given patient for the timestamp of a given scan. Parameters:
        patient_id (str): The patient's ID, which is shared across the MIMIC-III Matched Subset and the MIMIC-III Clinical Database.
        scan_time (pd.Datetime): The time at which the scan is taken (which should be sometime in between the admission date and discharge date for a given patient)
        """
        # find the indices in the admissions.csv file corresponding to this patient (list of their admissions)
        left_admissions_index = self.admissions['SUBJECT_ID'].searchsorted(patient_id, side = 'left')
        right_admissions_index = self.admissions['SUBJECT_ID'].searchsorted(patient_id, side = 'right')
        
        # list of admissions for this patient
        patient_admissions = self.admissions[left_admissions_index:right_admissions_index].reset_index(drop = True)

        # get the HADM ('hospital admission') codes for all these admissions
        hadm_codes = patient_admissions['HADM_ID']

        # get the start and end times for all these admissions
        start_times = pd.to_datetime(patient_admissions['ADMITTIME'])
        end_times = pd.to_datetime(patient_admissions['DISCHTIME'])

        # loop through the start_times and end_times ranges, checking to see if there is one which includes the time of this scan
        n_times = len(start_times)
        for i in range(n_times):
            # extract the values in this row
            start_time = start_times[i]
            end_time = end_times[i]
            hadm_code = hadm_codes[i]

            # check if this stay range includes the scan time
            if scan_time > start_time and scan_time < end_time:
                return hadm_code

        # if there were no valid ranges found, return None
        return None

    def get_diagnosis(self, hadm_code):
        """
        Return the diagnoses a patient received during a particular hospital stay. Parameters:
        hadm_code (int): The HADM ('hospital admission') code for this stay.
        """
        # find the entries in the diagnoses.csv file corresponding to this patient
        left_diagnosis_index = self.diagnoses['HADM_ID'].searchsorted(hadm_code, side = 'left')
        right_diagnosis_index = self.diagnoses['HADM_ID'].searchsorted(hadm_code, side = 'right')
        
        # if the two indices match, return None
        if left_diagnosis_index == right_diagnosis_index:
            return

        # get this patient's list of diagnoses
        patient_diagnoses = self.diagnoses[left_diagnosis_index:right_diagnosis_index]
        patient_diagnoses = np.array(patient_diagnoses['ICD9_CODE'])

        return patient_diagnoses

    def save_file(self, dir, record, scan_number):
        """
        A function which writes a single IP recording from the MIMIC-III database to a local directory. Parameters:
        dir (string): the patient dir of this file
        record (string): the record name within that dir
        scan_number: how to number the file
        """

        #print(f'Reading record {dir}/{record}')
        data = wfdb.rdrecord(record, pn_dir = dir)
         
        # get frequency and length of the original data
        in_fs = data.fs
        length = data.sig_len * in_fs # length of signal in seconds

        # the column that stores the IP scans
        ip_index = data.sig_name.index('RESP')

        # get an array holding the raw ip data
        ip_data = data.p_signal[:, ip_index]

        # interpolate the ip array to the desired frequency
        ip_data = self.interpolate_array(in_array = ip_data, in_fs = in_fs, out_fs = self.out_fs)

        # how close does it need to be to the original to be considered a flatline?
        flatline_thresh = 0.01

        # clean from the front, getting rid of initial flatline
        start_val = ip_data[0]
        start_index = 0

        data_length = len(ip_data)

        while start_index < data_length and abs(ip_data[start_index] - start_val) < flatline_thresh:
            start_index += 1

        # clean from the back, getting rid of the final flatline
        end_val = ip_data[data_length - 1]
        end_index = data_length - 1

        while end_index >= 0 and abs(ip_data[end_index] - end_val) < flatline_thresh:
            end_index -= 1

      
        # if the two pointers have swapped places, we've failed
        if end_index <= start_index:
            return 1
  
        # otherwise, trim flatlines from scan
        else:
            ip_data = ip_data[start_index:end_index] 

        # truncate the ip array if too long
        out_len = len(ip_data)
        max_len = int(self.max_scan_length * self.out_fs)
        if out_len > max_len:
            ip_data = ip_data[:max_len]
            out_len = max_len

        # clean the scan
        # commenting this out because I'm not sure it's doing anything
        ip_data = self.clean(ip_data)

        # if cleaning made the scan too short, return an error
        if len(ip_data) < self.min_clean_scan_length:
            return 1

        # save the scan
        filename = 'scan_' + str(scan_number) + '.npy'
        save_path = os.path.join(self.scan_dir, filename)
        np.save(save_path, ip_data)
        print(f'Saved {save_path}')
        
        # report success
        return 0
        
    def save_all(self):
        """
        A function that writes a set of IP recordings from the MIMIC database to a local directory. I think it all makes sense for us to run this separately on our own repos, generating smaller personal datasets that we can use to experiment, and then download the largest version of the dataset onto the Bouchet cluster. The total dataset is going to be very large, and so sharing it manually would be clunky.
        """
        total_start = time.time()
        header_download_time = 0

        # total number of records we have saved
        n_records = 0 
        # a counter to track how many records we have saved for each unique HADM
        records_per_visit = Counter()

        for patient in self.patient_dirs:
            patient_no = int(patient.split('/')[1][1:]) # patient numbers are stored as 'p12/p1234567'; we only want the numeric part
            # if we have already looked at this patient, abort
            if self.keep_old and (patient_no <= self.last_patient_recorded or patient_no in self.patients_to_skip):
                continue
            
            # location of this patient's dir in the repo
            absolute_dir = os.path.join(self.database_name, patient)

            # list of records associated with this patient 
            # (there may be multiple stays, and many records per stay)
            multi_records = wfdb.get_record_list(absolute_dir)

            ### loop through the records, saving the ones that have IP data
            for multi_record in multi_records:
                # check to make sure this is a multirecord file (special formatting with dashes)
                # format should be '{patient_id}-{year}-{month}-{day}-{hour}-{minute}.hea'
                contains_five_dashes = (len(multi_record.split('-')) == 6)
                contains_no_underscores = (len(multi_record.split('_')) == 1)
                not_numeric = not (multi_record.split('.')[0][-1] == 'n')
                not_layout = (multi_record.count('layout') == 0) 

                if not (contains_five_dashes and contains_no_underscores and not_numeric and not_layout):
                    continue

                # get the header, which contains information about what data this file contains
                start = time.time()
                # if we are using locally headers, read them in
                if self.local_headers:
                    #print('Reading header...')
                    header_path = os.path.join(self.header_dir, patient, multi_record)
                    try:
                        header = wfdb.rdheader(header_path, rd_segments = True)
                    except: # if we didn't download all the necessary headers
                        #print(f'WARNING: Couldn\'t find header {header_path}')
                        continue
                    #print('Finished reading header')
                # otherwise, download them
                else:
                    try:
                        header = wfdb.rdheader(multi_record, pn_dir = absolute_dir, rd_segments = True)
                    except: # if we didn't download all the necessary headers
                        #print(f'WARNING: Couldn\'t find header {header_path}')
                        continue
                end = time.time()
                header_download_time += end - start
                fs = header.fs # get frequency


                # get a list of all the record files that include a RESP measurement (IP scan)
                ip_record_indices = header.get_sig_segments('RESP')
                ip_records = [header.segments[i] for i in ip_record_indices]

                # loop through these files, saving up to {records_per_stay} of them which meet the min length requirement
                for record in ip_records:
                    # some records are None; skip them
                    if not record:
                        continue

                    # ignore this one if it is too short
                    if record.sig_len < fs * self.min_scan_length:
                        continue

                    # also ignore it if it is too long
                    if record.sig_len > fs * self.max_scan_length:
                        continue

                    ### parse the multi_record string
                    # first, remove the leading patient id
                    first_dash_index = multi_record.find('-')

                    # the patient id, stored as int
                    patient_id = int(multi_record[1:first_dash_index])

                    # a string containing the scan time
                    scan_time_string = multi_record[first_dash_index + 1:]

                    # convert this to pandas datetime format
                    scan_time = pd.to_datetime(scan_time_string, format = "%Y-%m-%d-%H-%M")

                    # check if this corresponds to a HADM
                    hadm_id = self.get_patient_hadm(patient_id, scan_time)

                    # abort if we couldn't find a HADM
                    if not hadm_id:
                        continue

                    # abort if we already have enough records from this HADM
                    if records_per_visit[hadm_id] >= self.max_records_per_stay:
                        continue

                    # otherwise, check if we can get a diagnosis
                    icd9_codes = self.get_diagnosis(hadm_id)
                    
                    # if we didn't get any icd9 codes, abort
                    if icd9_codes is None:
                        #print(f'No diagnosis found for patient {patient_id}, HADM {hadm_id}')
                        continue

                    # combine icd9 codes into a single string
                    icd9_string = "-".join(icd9_codes)

                    # the filename often comes as a list of identical strings, not sure why
                    file_name = record.file_name
                    if isinstance(file_name, list):
                        file_name = file_name[0]
                    # remove the extension
                    file_name = file_name.split('.')[0]

                    # ignore this record if it has a tilde (I'm not sure what these files are)
                    if '~' in file_name:
                        continue

                    # now, save the record
                    return_code = self.save_file(dir = absolute_dir, record = file_name, scan_number = self.scan_number)

                    # abort if save procedure failed
                    if return_code == 1:
                        continue
 
                    # write a new line to the key
                    new_key_entries = [self.scan_number, scan_time_string, hadm_id, patient_id, icd9_string]
                    # make these strings so they can be written to the file 
                    new_key_entries = [str(entry) for entry in new_key_entries]
                    #write them to the file
                    with open(self.key_path, 'a') as f:
                        f.write(','.join(new_key_entries) + '\n')

                    # append to necessary info arrays
                    self.scan_number += 1
                    print(f'Saved file {file_name} from multi-record {multi_record}')


                    # record an extra record associated with this HADM
                    records_per_visit[hadm_id] += 1
 
                    # if we have already saved the max total number of records, we are done    
                    n_records += 1
                    if n_records == self.max_num_records:
                        total_end = time.time()
                        print(f'Total time: {total_end - total_start}')
                        print(f'Header download time: {header_download_time}')
                        return
            
    def clean(self, scan):
        """
        A script to remove bad scans (flatlines and NaN values). Parameters
        scan (List(float)): the time series of the scan
        """
        ### Remove nans
        # find locations of non-nan values
        valid_indices = np.reshape(np.where(~np.isnan(scan)), (-1))
        # if there are no valid indices, we fail
        if len(valid_indices) == 0:
            return []
        # if the non-nan values form a continuous range, keep them
        if len(valid_indices) == valid_indices[-1] - valid_indices[0] + 1:
            scan = scan[valid_indices]
        # if there are nans in the middle, we give up on this scan
        else:
            return []

        ### Remove flatlines
        # some scans are flat all the way through; we will throw them out
        if (scan == scan[0]).all():
            return []

        # otherwise, return the clean scan
        return scan

# save the database
dataset = mimic_dataset(out_fs = 25, max_records_per_stay = 10, min_scan_length = 60, max_scan_length = 600, min_clean_scan_length = 30, keep_old = True, local_headers=False, last_patient_recorded = 11431)

dataset.save_all()
