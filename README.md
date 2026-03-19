# Boundary Layer Aeroelastic Stability Tool (BLAST)

A modular, object-oriented finite element solver for 1D and 2D stability problems. 

## Overview
This code performs linear stability analysis on fluid flows. It solves the Generalized Eigenvalue Problem (GEVP) and the Polynomial Eigenvalue Problem (PEP) using standard shift-invert Arnoldi methods, backed by UMFPACK factorization for highly ill-conditioned systems.

## Installation

Miniconda installation in Windows:
1. Open command prompt (CMD) and paste:
curl https://repo.anaconda.com/miniconda/Miniconda3-latest-Windows-x86_64.exe --output .\Miniconda3-latest-Windows-x86_64.exe
2. Go to Home folder and run the Miniconda3-latest-Windows-x86_64.exe file. Follow instructions.
3. Got to Start > Anaconda Prompt. Click and open a terminal.
4. Create virtual environment:
conda create -n fsi_env -c conda-forge python=3.13 ...
% Plot packages
pyqt        % Popup plot windows
ipykernel   % Interactive window
ipympl      % Interactive plots (to zoom, pan, etc.)
% Scientific packages
numpy scipy scikit-umfpack 
% Postprocessing packages
matplotlib
pyvista
5. Any new package can be installed by opening the Anaconda Prompt
conda activate fsi_env
conda install -c conda-forge xxxx
6. To see packages installed (it also shows the path)
conda list

VSCode setup
1. Settings > Extensions > Install Python
2. File > Open Folder... (choose root directory of the project)
3. Ctrl + Shipt + P and type "Terminal: Select Default Profile" > Select Command Prompt > Trash can in any open terminal > Terminal > New Terminal
3. Open a .py file, go to bottom right corner and click (env) XXX or Python XXX > Browse > Find fsi_env environment (C:\Users\username\miniconda3\envs\fsi_env) > Click on python.exe
4. In the interactive window, top right corner, click Python XX > Select Another Kernel... > Python Environments > Choose fsi_env
5. Open VS Code Settings (Gear icon > Settings) > In the search bar at the top, type: notebookFileRoot > Look for the setting called Jupyter: Notebook File Root and change the text box from ${fileDirname} to ${workspaceFolder} (this will make the root folder the default path when running any .py script in any subfolder in interactive mode)
6. To setup the root folder as the main path, create a "setup.py" file in the root folder and put:

from setuptools import setup

setup(
    name="name",
    version="XX",
    packages=["folder_name",...], % Here add any subfolder that you want to add to the path, it must contain an empty __init__.py file 
)

7. Type in the terminal: "pip install -e ."


We recommend using Conda to manage dependencies. To set up the environment, run:

```bash
git clone [https://github.com/david-roca/BLAST.git](https://github.com/david-roca/BLAST.git)
cd BLAST
conda env create -f environment.yml
conda activate fsi_env