# GPU-Work-Mapping-Strategies-for-Gradient-Boosted-Tree-Inference
GPU Work-Mapping Strategies for Gradient-Boosted Tree Inference

Course: Parallel and Distributed Computing (PDC), University of Lahore
Section: D, Project: Health Analytics I
Group ID: <D-XX>

Members	        SAP ID 
> Wahad Ahmed	70146990 
> Noraiz Zaman	70148863 
> Al Abad Adil 70148954
   
1. Overview: 
This project studies how the way work is assigned to GPU threads affects the speed of gradient-boosted decision tree (GBDT) inference. Three popular models (XGBoost, LightGBM and CatBoost) are trained on a health dataset, their trees are exported to a common flat format, and prediction is re-implemented as custom CUDA kernels written in PyCUDA. Three work-mapping strategies are benchmarked on a Colab Tesla T4 GPU, and kernel time is measured across thread-block sizes and batch sizes.

2. Why this is a parallel computing problem

A trained GBDT model is a set of trees. Predicting one row means walking every tree from root to leaf and summing the leaf values. This is massively data-parallel:

Rows are independent of each other.
Trees are independent of each other.

That makes it a natural fit for the GPU's SIMT model. The open question is how to map rows and trees onto threads, which is what this project measures.

3. Strategies compared:
#	Strategy	Mapping	Combining results	Trade-off
1.	Thread per row	1 thread walks all 100 trees of one row	Plain sum in a register	Simple, no atomics, but too few threads at small batches
2.	Thread per (row, tree)	1 thread walks one tree of one row (100x more threads)	atomicAdd into the row's total	Fills the GPU at small batches, but suffers atomic contention
3.	Warp per row	The 32 threads of a warp split the trees of one row	Warp shuffle reduction (__shfl_down_sync)	Fine-grained without atomics, but adds reduction cost

Key idea: small batches cannot fill the GPU with one thread per row, so finer-grained mappings can win. At large batches the simple mapping often wins because it needs no atomics and no reduction.

4. Experimental setup:
Item	Value
Hardware	NVIDIA Tesla T4 (Google Colab), 40 streaming multiprocessors, warp size 32
Models	XGBoost, LightGBM, CatBoost
Model shape (fixed for all groups)	100 trees, depth 6, learning rate 0.1
Random seed	42
Train/test split	80/20, stratified
Batch sizes	1,024 / 16,384 / 262,144 rows
Threads per block	32, 64, 128, 256, 512, 1024
Repeats	5 per configuration
Timed region	Kernel only (host-to-device transfer excluded)
Correctness check	GPU outputs compared to library predictions (tolerance 1e-3)
5. Pipeline:
Hardware check: confirms a Tesla T4 is attached.
Install: pycuda and catboost.
Teacher-provided kit: data loading, frozen training, tree export, CUDA kernels, benchmarking, graphing.
Group setup: Group ID and members; the dataset is downloaded automatically.
Data cleaning (our code): see section 6.
Data gate: automatic validation of the cleaned data.
Training: the three models with fixed settings.
Tree export check: every exported forest must reproduce the library output (ok=True).
GPU experiment: all strategies, block sizes and batches.
Graphs and results summary.
Written findings.
Run verification log.
6. Dataset and cleaning:
Dataset: <dataset name and source>
Target: converted to binary 0/1 by the fixed rule <rule from dataset sheet>
Size before cleaning: <rows> x <columns>; after cleaning: <rows> x <columns>

Cleaning steps (each one is justified in the notebook comments):

Step	Reason
Replace infinite values with missing	Infinite values break tree thresholds
Convert numeric-looking text to numbers	Recovers real numeric features
Drop ID-like columns	Unique per row, no learnable pattern
Drop free-text and columns with more than 50 categories	One-hot would explode the feature count
Drop columns more than 50% empty	Imputing would invent most of the data
One-hot encode remaining categorical columns	Trees need numbers; avoids a false ordering
Fill missing numeric values with the median	Robust to outliers, keeps every row
Drop constant columns	They can never split a tree

The target column is never modified or used to build features. No rows are dropped.

7. Results:

Fill this section from your own run. Do not copy numbers from anywhere else.

Model quality (test AUC): XGBoost <..>, LightGBM <..>, CatBoost <..>

Correctness: all GPU outputs match the libraries: <True/False>

Graph 1: kernel time vs threads per block for each strategy.
Graph 2: best time of each strategy per model and batch size.

Model	Batch	Best strategy	Best threads/block	Kernel time (ms)
<model>	1,024	<..>	<..>	<..>
<model>	16,384	<..>	<..>	<..>
<model>	262,144	<..>	<..>	<..>

Discussion: <which strategy won at small vs large batches, and why>

8. PDC concepts demonstrated

Data parallelism, SIMT execution and warps, thread blocks and grids, occupancy, warp divergence (rows take different paths through a tree), memory coalescing, atomic contention, warp-level reduction, host-to-device transfer cost, latency vs throughput, speedup and Amdahl's law.

9. How to run
Open Google Colab and upload PDC_Project_Health_I.ipynb (File > Upload notebook).
Set Runtime > Change runtime type > T4 GPU.
In Step 4, fill in GROUP_ID and MEMBERS, and allow Google Drive access when asked.
Run all cells in order (or Runtime > Restart session and run all).
The last cell prints a run verification log, which must stay in the submitted notebook.
10. Repository structure
.
├── PDC_Project_Health_I.ipynb   # full project notebook (run on Colab T4)
├── README.md                    # this file
└── figures/                     # exported graphs (optional)
11. Requirements
Google Colab with a Tesla T4 GPU
Python 3, numpy, pandas, scikit-learn, xgboost, lightgbm, catboost, pycuda (all installed or preinstalled by the notebook)
12. Acknowledgements

Project kit Tree libraries: XGBoost, LightGBM, CatBoost. GPU programming via PyCUDA.
