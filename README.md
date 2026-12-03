# CSDI 

**main** : CSDI.ipynb. The user must change these following parameters and path on the second box :
  - training : True if we want to train, False if we already have a trained model (example with csdi_best.pt)
  - imptutation : True if we want to impute data on dataset, False if we already have imputations (example with imputation_csdi.npz
  - carving : True if we want to carve dataset for the test (to have metrics)
  - random : True if we want a random carving for the training. At each batch, the model hides between 0 and 100 % of the observed points. 
  - path_model : to save the trained model
  - path_history : to save the loss during the training (in csv)
  - path_imp : to save imputations
  - device : 'cpu' or 'cuda' (if GPU)
  - **not mandatory :**
  - data_test : hourly omni data for 1 solar cycle
  - QUICK_TEST : True to train on a small model to test validity of the code
  - L : int (=48 by default) number of hours by window, must be higher than the missing data duration
  - MIN_OBS : float between 0 and 1 (=0.2 by default), minimum number of points observed in a window in percent, we keep only these windows
  - EPOCHS : (=50 by default) sufficient to seeing the loss converged, but we can put an higher value

**functions** : csdi_functions.py

**Examples of results** :
  - model already trained : csdi_best.pt
  - csdi_history.csv : loss during the training (csdi_best.pt)
  - imputation_csdi.npz : imputation on 1996-2007 dataset with the csdi_best.pt model. (no carving)
  - imputation_csdi_carving.npz  : imputation  1996-2007 dataset with the csdi_best.pt model. (with carving)
