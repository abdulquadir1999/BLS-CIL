# BLS-CIL: Class Imbalance Broad Learning System via Dual Weighting and Layer Trimming

Please cite the following paper if you are using this code. Reference: M. Tanveer, A. Mishra, M.sajid and A. Quadir. "BLS-CIL: Class Imbalance Broad Learning System via Dual Weighting and Layer Trimming, Pattern Recognition. Doi: https://doi.org/10.1016/j.patcog.2025.112940

Overview
BLS-CIL is a MATLAB implementation of a Broad Learning System designed to handle class-imbalanced binary classification problems. The model addresses imbalance through two core innovations:

•	Dual Weighting: Separate KNN-based instance weights are computed for positive and negative classes using kernel density estimation (KDE) and KL divergence relative to a global Gaussian prior.
•	Layer Trimming: A trimmed mean operation is applied to both the feature mapping layer and the enhancement layer to reduce the influence of outliers.

The optimization is solved in closed form, yielding a fast, single-shot training procedure without iterative gradient descent. This repository provides a fixed-hyperparameter demo of the BLS-CIL model. For the full hyperparameter search settings and experimental details, please refer to the published paper.



%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% 
The experiments are executed on a computing system possessing Matlab R2024b software, an Intel(R) Xeon(R) CPU E5-2697 v4 processor operating at 2.30 GHz with 256-GB Random Access Memory (RAM), and a Windows-11 operating platform.

We have put a demo of the BLS-CIL model

Description of files: 
Main.m:	Main entry point. Loads all CSV datasets from the working directory, applies z-score normalization, performs 70/30 train/test split, sets hyperparameters, and calls BLS_Classification for each dataset.containing the codes and datasets on which you wish to run the algorithm. 
BLS_Classification.m: Wrapper function that calls train() and validation(), returning train/test accuracies and runtimes.
Dataloader.py: To load the dataset.
train.m: Core training function. Builds feature mapping and enhancement layers, applies trimmed mean, computes dual sample weights, and solves for output weights W in closed form.
validation.m: Applies the trained model to test data and computes classification accuracy using softmax probabilities.
applyTrimmedMean.m: Reduces outlier influence by subtracting the trimmed mean from each feature column of a layer output.
calculate_weights.m: Computes KNN-based per-sample weights using KDE-estimated local density and KL divergence relative to a global Gaussian distribution.
func_gaussian_probability.m: Fits a multivariate Gaussian to the data and returns per-sample probability values used in weight computation.
positive_weight.m: Extracts positive-class samples and calls calculate_weights() to assign instance weights.
negative_weight.m: Extracts negative-class samples and calls calculate_weights() to assign instance weights.


For the detailed experimental setup, please follow the paper. If you find any bugs/issues, please write to A. Quadir (mscphd2207141002@iiti.ac.in).



