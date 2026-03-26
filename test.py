import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

def load_grid(file_path):
    """
    Loads a grid from a .npy file. The grid should be a 2D NumPy array 
    containing 0s (blocked) and 1s (unblocked).
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    return np.load(file_path)

def plot_grid(grid):
    """
    Plots a grid using matplotlib. The grid is assumed to be a 2D array of 0s and 1s.
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    grid_array = np.array(grid, dtype=int)
    height, width = grid_array.shape
    
    # Display the grid with origin at the bottom-left.
    ax.imshow(
        grid_array,
        cmap='gray',
        origin='lower',
        extent=[0, width, 0, height],
        interpolation='nearest'
    )
    
    ax.set_aspect('equal')
    ax.set_xticks(range(0, width + 1, 10))
    ax.set_yticks(range(0, height + 1, 10))
    ax.set_xticks(range(0, width + 1, 1), minor=True)
    ax.set_yticks(range(0, height + 1, 1), minor=True)
    
    ax.grid(which='major', color='black', linestyle='-', linewidth=1)
    ax.grid(which='minor', color='gray', linestyle=':', linewidth=0.5)
    
    ax.set_title("Grid Visualization")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    plt.show()

def open_and_show_grid(file_path):
    """
    Loads the grid from the specified file and displays it.
    """
    grid_filename = f"grid_worlds/grid_48.npy"
    grid = load_grid(grid_filename)    
    plot_grid(grid)

if __name__ == '__main__':
    open_and_show_grid("grid_worlds/grid_48.npy")