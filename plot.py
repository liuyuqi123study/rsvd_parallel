import matplotlib.pyplot as plt
import numpy as np

# Data
workers = np.array([1, 2, 4, 8, 16, 32, 64])
dense_time = np.array([2325.62, 1544.17, 1040.41, 1437.19, 1014.83, 1026.79, 857.44])
sparse_total = np.array([9796.31, 6736.59, 5166.61, 4653.17, 4882.63, 4673.81, 4316.19])

sketch = np.array([108.19, 81.88, 73.02, 66.99, 69.76, 79.43, 63.83])
spmm = np.array([8075.61, 5158.28, 3596.42, 3062.25, 3144.80, 2912.54, 2772.46])
cholqr2 = np.array([1082.32, 1009.15, 1045.36, 1006.59, 1138.18, 1128.05, 1009.58])
smallsvd = np.array([355.61, 322.19, 315.12, 344.38, 368.29, 365.65, 323.69])

# Create figure with two subplots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

# --- Plot 1: Dense vs Sparse Total ---
ax1.plot(workers, dense_time, marker='o', linewidth=2, label='Dense Avg Time', color='tab:blue')
ax1.plot(workers, sparse_total, marker='s', linewidth=2, label='Sparse Avg Total', color='tab:orange')
ax1.set_xscale('log', base=2)
ax1.set_xticks(workers)
ax1.get_xaxis().set_major_formatter(plt.ScalarFormatter())
ax1.set_xlabel('Workers (Parlay / OpenMP)', fontsize=12)
ax1.set_ylabel('Time (ms)', fontsize=12)
ax1.set_title('Overall Scaling: Dense vs Sparse', fontsize=14)
ax1.grid(True, which="both", ls="--", alpha=0.5)
ax1.legend(fontsize=11)

# --- Plot 2: Sparse Breakdown ---
ax2.plot(workers, sketch, marker='o', label='Sketch')
ax2.plot(workers, spmm, marker='s', label='SpMM')
ax2.plot(workers, cholqr2, marker='^', label='CholQR2')
ax2.plot(workers, smallsvd, marker='d', label='SmallSVD')
ax2.set_xscale('log', base=2)
ax2.set_xticks(workers)
ax2.get_xaxis().set_major_formatter(plt.ScalarFormatter())
ax2.set_xlabel('Workers (Parlay / OpenMP)', fontsize=12)
ax2.set_ylabel('Time (ms)', fontsize=12)
ax2.set_title('Sparse Breakdown by Phase', fontsize=14)
ax2.grid(True, which="both", ls="--", alpha=0.5)
ax2.legend(fontsize=11)

plt.tight_layout()
plt.savefig('scaling_benchmark.png', dpi=300)
plt.show()