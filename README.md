# Sparse Batch Optimization for 6-DOF Pose Estimation with IMU-Camera Fusion

This repository contains a Python implementation of a batch nonlinear least-squares estimator for Assignment 3 of the University of Toronto's AER1513 course ("Starry Night Dataset").

The goal is to estimate the full 3D position and orientation trajectory of a sensor head as it moves through space. The solution fuses measurements from two different sensors—a stereo camera and an Inertial Measurement Unit (IMU)—using the Gauss-Newton method.

## 🛰️ The Problem: Sensor Fusion

This assignment solves a nonlinear 3D estimation problem. The objective is to find the vehicle's pose (position and orientation) by fusing data from its onboard sensors:

1.  **Inertial Measurement Unit (IMU):** Provides translational and rotational velocity measurements. This data is used in the **motion model**. As shown in the problem description, using the IMU alone for dead reckoning results in significant drift (see Fig. 3.9 in `problem.pdf`).

2.  **Stereo Camera:** Provides pixel-coordinate observations of 20 known point-feature landmarks located on the floor. This data is used in the **observation model**.

A key challenge is that neither sensor is sufficient on its own. The problem document highlights that for over 650 timesteps, the stereo camera sees fewer than three landmarks (see Fig. 3.10). With fewer than three points, it's impossible to uniquely determine the camera's 6-DOF pose from a single frame.

Therefore, to get an accurate estimate, the IMU's motion data and the camera's visual measurements **must be fused** in a single optimization.

## 🐍 Code Structure

The entire estimator is implemented in `main.py`.

**Note on Naming:** While the main class is named `DroneKF`, the dataset described in the problem brief pertains to a "vehicle" or "sensor head" moved by a tripod, not necessarily a drone.

### `DroneKF` Class

* **`__init__(self, ...)`:**
    * Loads the `dataset3.mat` file.
    * Initializes constants, such as the number of landmarks (M=20) and timesteps (K).
    * Sets up the process noise (`Qk`) and measurement noise (`Rk`) covariance matrices based on the provided data variances.
    * Performs an initial **dead reckoning** pass using only the IMU data (motion model) to generate the *initial guess* for the trajectory, as required by the assignment.

* **`solve(self)`:**
    * This is the core of the batch estimator, which implements the iterative Gauss-Newton algorithm.
    * **1. Build Residuals & Jacobians:** In each iteration, it calculates the error (residual) and Jacobian for:
        * The **motion model** (IMU data).
        * The **observation model** (stereo camera measurements).
    * **2. Form Normal Equations:** It assembles all Jacobians into a single, large, sparse matrix `H` and all residuals into a vector `e`. It then forms the normal equations `A = H.T @ W_inv @ H` and `b = H.T @ W_inv @ e`.
    * **3. Solve Sparse System:** It uses `sksparse.cholmod.cholesky` to efficiently solve the sparse linear system `A * x = b` for the update step `x`.
    * **4. Update & Iterate:** The trajectory estimate (`Top_vk_i`) is updated, and the process repeats until convergence.
    * **5. Compute Covariance:** After the final iteration, it inverts the `A` matrix (`factor.inv()`) to get the posterior covariance. The diagonal of this matrix provides the variance for the `±3σ` uncertainty envelopes.

* **Helper Methods:**
    * `stereo_cam(p)` and `stereo_cam_jac(p)`: Implement the stereo camera projection model (Eq. 3.5) and its analytical Jacobian.
    * `plot_errors()`, `plot_landmarks()`, `traj_plot()`: Helper functions to generate the plots required for the assignment analysis.

## 📊 Generated Figures

The script generates visualizations for analysis.

![Trajectory comparison plot showing the ground truth path (green) and the final optimized path (blue). The estimator successfully corrects the significant drift from the initial IMU-only dead-reckoning guess.](./both_trajectory.png)

![A plot of the number of visible landmarks at each timestep. The red dots highlight timesteps where fewer than 3 landmarks are visible. These periods are where the IMU data is critical to prevent the estimate from failing.](./landmark_visibility.png)

## 🚀 Getting Started

1.  **Install System Dependencies:**
    `scikit-sparse` requires the SuiteSparse library.

    ```bash
    sudo apt-get install libsuitesparse-dev
    ```

2.  **Install Python Dependencies:**

    ```bash
    pip install -r requirements.txt
    ```

3.  **Get the Data:**
    Ensure the `dataset3.mat` file (provided with the original assignment) is in the root of this repository.

4.  **Run the Estimator:**
    Uncomment the desired functions (e.g., `drone_kf.solve()`, `drone_kf.plot_errors()`, etc.) in the `if __name__ == '__main__':` block at the bottom of `main.py`.

    ```bash
    python main.py
    ```

    The script will run the estimation, save data to the `/data` directory (which will be created), and display the plots.

## Data Source

The dataset and problem statement originate from the AER1513 course materials published by the Autonomous Space Robotics Lab (ASRL) at the University of Toronto Institute for Aerospace Studies (UTIAS).

> Barfoot, T. D., "State Estimation for Aerospace Vehicles -- AER1513 Course Assignments," [utiasASRL/aer1513](https://github.com/utiasASRL/aer1513).