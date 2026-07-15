# -*- coding: utf-8 -*-
"""
Created on Mon May 12 12:53:59 2025
@author: Rodrigo Dalvit
"""

#%% Import necessary modules
from IPython import get_ipython
get_ipython().magic('reset -sf')  # Reset environment, '-sf' forces a reset without confirmation
get_ipython().magic('clear')
import os
import sys
import subprocess
import shutil

# add combinato folder and subfolders to the system path
project_root = r'D:\sleep_2-main\combinato'
for root, dirs, files in os.walk(project_root):
    if root not in sys.path:
        sys.path.append(root)

#%% Step 1: Select a folder
# data_folder = filedialog.askdirectory(title="Select Data Folder")
data_folder = r"D:\sleep_data\sub024\sleep_2\.h5 files"
os.chdir(data_folder)

#%% Step 2: Get list of .h5 files and save to do_extract.txt
with open("do_extract.txt", "w") as outfile:
    for file in os.listdir():
        if file.endswith(".h5"):
            outfile.write(file + "\n")

#%% Step 3: Spike detection
subprocess.run([
    "python", r"D:\sleep_2-main\combinato\css-extract.py",
    "--h5", "--h5sr", "30000", "--jobs", "do_extract.txt"
])

#%% Step 4: Artifact rejection
subprocess.run(["python", r"D:\sleep_2-main\combinato\css-find-concurrent.py"])
subprocess.run(["python", r"D:\sleep_2-main\combinato\css-mask-artifacts.py"])

#%% Step 5: Overview GUI - generate txt for next step
os.chdir(data_folder)
subprocess.run(["python", r"D:\sleep_2-main\combinato\css-overview-gui.py"])
shutil.copy("do_sort_pos.txt", "do_sort_neg.txt")

#%% Step 6: Start sorting
# OBS.: Make sure to manually rename the file if needed before running this
# OBS.: If you accidentally run the `css-prepare-sorting.py` line twice, delete the corresponding "sort_neg_bjg.txt"
# or "sort_pos_bjg.txt" file, re-run the `css-prepare-sorting.py`, then proceed to `css-cluster.py
subprocess.run(["python", r"D:\sleep_2-main\combinato\css-prepare-sorting.py", "--pos", "--jobs", "do_sort_pos.txt"])
subprocess.run(["python", r"D:\sleep_2-main\combinato\css-prepare-sorting.py", "--neg", "--jobs", "do_sort_neg.txt"])

subprocess.run(["python", r"D:\sleep_2-main\combinato\css-cluster.py", "--jobs", "sort_pos_rd8.txt"])
subprocess.run(["python", r"D:\sleep_2-main\combinato\css-cluster.py", "--jobs", "sort_neg_rd8.txt"])

subprocess.run(["python", r"D:\sleep_2-main\combinato\css-combine.py", "--jobs", "sort_pos_rd8.txt"])
subprocess.run(["python", r"D:\sleep_2-main\combinato\css-combine.py", "--jobs", "sort_neg_rd8.txt"])

#%% Step 7: Inspect results
# Copy do_sort_.txt to do_manual_.txt manually, or via Python:
shutil.copy("do_sort_pos.txt", "do_manual_pos.txt")
shutil.copy("do_sort_neg.txt", "do_manual_neg.txt")

#%% Step 8: Launch GUI for manual inspection
subprocess.run(["python", r"D:\sleep_2-main\combinato\css-gui.py"])
