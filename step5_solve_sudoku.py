"""
5 : Resolution du sudoku par backtracking.
"""

import numpy as np
import cv2
from pathlib import Path

from src.solver import solve, validate_grid, print_grid, visualize_solution

GRID_FILE = "sudoku_grid.txt"
GRID_IMG = "grid_extracted.png"


def main():
    if not Path(GRID_FILE).exists():
        print(f"Fichier introuvable: {GRID_FILE}")
        print("Lancer d'abord step4_extract_digits.py")
        return

    original = np.loadtxt(GRID_FILE, dtype=int)
    print_grid(original, "Grille initiale:")

    valid, msg = validate_grid(original)
    if not valid:
        print(f"Grille invalide : {msg}")
        return

    print("\nRésolution en cours...")
    grid = original.copy()
    if solve(grid):
        print_grid(grid, "Solution:")
        np.savetxt("sudoku_solution.txt", grid, fmt="%d")
        print("\n[sauvegarde] sudoku_solution.txt save")
        vis = visualize_solution(GRID_IMG, original, grid)
        cv2.imwrite("sudoku_solved.png", vis)
        print("sudoku_solved.png save")
    else:
        print("Aucune solution trouvée.")


if __name__ == "__main__":
    main()
