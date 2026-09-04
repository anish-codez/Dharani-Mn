import numpy as np
import matplotlib.pyplot as plt

fig, axs = plt.subplots(1, 3, figsize=(16, 4.5))

# 1. Gaussian Reef Axis
dist = np.linspace(-350, 350, 500)
peak_grade, sigma = 42.0, 150
axis_grade = peak_grade * np.exp(-(dist ** 2) / (2 * sigma ** 2))
axs[0].plot(dist, axis_grade, color='#2B6CB0', lw=2.5)
axs[0].axvline(0, color='red', linestyle='--', label='Reef Axis (0m)')
axs[0].set_title('Gaussian Reef Axis Grade Falloff', fontsize=11, fontweight='bold')
axs[0].set_xlabel('Distance from Axis (m)')
axs[0].set_ylabel('Mn Grade (%)')
axs[0].grid(True, alpha=0.3)
axs[0].legend()

# 2. Nonlinear Rainfall Penalty
rain = np.linspace(0, 100, 500)
penalty = 0.12 * rain + (0.01 * np.maximum(0, rain - 40) ** 1.3)
axs[1].plot(rain, penalty, color='#C53030', lw=2.5)
axs[1].axvline(40, color='orange', linestyle='--', label='40mm Threshold')
axs[1].set_title('Haul Cycle Rain Penalty (Nonlinear)', fontsize=11, fontweight='bold')
axs[1].set_xlabel('Rainfall (mm)')
axs[1].set_ylabel('Delay Added (Minutes)')
axs[1].grid(True, alpha=0.3)
axs[1].legend()

# 3. Inverse Silica Relation
mn = np.linspace(5, 50, 500)
sio2 = np.clip(35 - (mn * 0.45), 3, 40)
axs[2].plot(mn, sio2, color='#2F855A', lw=2.5)
axs[2].set_title('Silica vs Manganese (Inverse Chemistry)', fontsize=11, fontweight='bold')
axs[2].set_xlabel('Mn Grade (%)')
axs[2].set_ylabel('SiO2 (%)')
axs[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('formula_visualizations.png', dpi=300)
plt.show()