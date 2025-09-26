# Social Network Analysis and BFS Optimization

This project demonstrates the creation of a simple social network and implements a friend recommendation system using a Breadth-First Search (BFS) algorithm.

The repository contains two versions of the analysis script:

1.  **`social_network_vectorized.py` (Recommended)**: A stable and lightweight script that showcases a high-performance, **vectorized** friend recommendation algorithm using **NumPy**. This version is guaranteed to work on most systems without issues.

2.  **`social_network_full_comparison.py`**: The complete, original script that compares the performance of the vectorized NumPy approach against a traditional loop-based approach accelerated with **Numba**. This version is more complex and may require troubleshooting to install `numba` correctly (see note below).

## Which Script to Run?

-   For a quick and reliable demonstration of the project's core features, run **`social_network_vectorized.py`**.
-   If you are interested in performance optimization and want to see the Numba vs. NumPy comparison, try running **`social_network_full_comparison.py`**.

---

### A Note on the `numba` Library

The `numba` library is extremely powerful for accelerating Python code, but it can sometimes be difficult to install on certain systems, particularly on Windows. If you have trouble installing the dependencies for the full comparison script, you may need to:
-   **Run your terminal as an Administrator** before running `pip install`.
-   Ensure you have the required C++ build tools installed.

Because of these potential issues, the `_vectorized` version is provided as a stable fallback.

---

## How to Run the Recommended (Vectorized) Version

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/Anibalrojo/python-social-network-analysis
    cd python-social-network-analysis
    ```

2.  **Create a virtual environment (recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install the dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Run the script:**
    ```bash
    python social_network_vectorized.py
    ```

## How to Run the Full Comparison Version

1.  **Follow steps 1 and 2 above.**

2.  **Install the full dependencies (may require Administrator rights):**
    ```bash
    pip install -r requirements_full.txt
    ```

3.  **Run the script:**
    ```bash
    python social_network_full_comparison.py
    ```

## Sample Output

Both scripts will produce a visualization of the generated social network in the `output/` directory.

![Social Network Graph](./output/social_network_graph.png)
