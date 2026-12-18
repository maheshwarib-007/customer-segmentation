# Week-04: The Pattern Discovery Engine

## Project Overview
This repository contains the unsupervised machine learning solution for the Week 04 Capstone Project: The Pattern Discovery Engine. It builds a customer segmentation system using K-Means clustering, Elbow analysis, Silhouette scores, and PCA dimensionality reduction.

## Repository Structure
- `dataset/`: Contains generated data (in-memory generation used for storage compliance).
- `notebooks/`: Contains Jupyter notebooks for K-Means and PCA analysis.
- `results/`: Contains output visualizations (`elbow_curve.png`, `cluster_visualization.png`, `pca_visualization.png`).
- `report/`: Contains the final PDF report (`Unsupervised_ML_Report.pdf`).

## Implementation Summary
- **Challenge 01**: Selected behavioral features, scaled data with `StandardScaler`, and applied K-Means clustering.
- **Challenge 02**: Performed Elbow Method analysis across multiple $K$ values, calculated inertia, and validated clusters using Silhouette Scores to justify $K = 5$.
- **Challenge 03**: Applied Principal Component Analysis (PCA) to reduce dimensionality into 2 principal components while retaining data variance.
- **Challenge 04**: Profiled the 5 customer segments into meaningful business groups and generated actionable marketing recommendations.
-