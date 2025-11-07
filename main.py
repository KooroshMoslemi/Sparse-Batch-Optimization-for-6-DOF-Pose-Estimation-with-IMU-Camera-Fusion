import matplotlib.pyplot as plt
import numpy
from modern_robotics import *
from pylgmath import *
import numpy as np
import math
import os
import random
from scipy.io import loadmat
import matplotlib
from matplotlib import animation
from scipy.linalg import block_diag
from scipy.sparse.linalg import spsolve
from scipy.sparse import vstack, csc_matrix
from sksparse.cholmod import cholesky
import time

matplotlib.use('TkAgg')

random.seed(1)
np.random.seed(1)


class DroneKF:
    """Implements a batch non-linear least squares estimator for the drone dataset."""

    def __init__(self, dead_reckon_init=None, k1=1215, k2=1714):
        """Load the dataset, initialise nominal/perturbation states, and cache constants."""
        self.uncertainty_envelope = None
        self.k1 = k1
        self.k2 = k2
        data = loadmat('dataset3.mat')

        self.theta_vk_i, self.r_i_vk_i, self.t, self.w_vk_vk_i, \
        self.w_var, self.v_vk_vk_i, self.v_var, self.rho_i_pj_i, \
        self.y_k_j, self.y_var, self.C_c_v, self.rho_v_c_v, self.fu, \
        self.fv, self.cu, self.cv, self.b = data['theta_vk_i'], data['r_i_vk_i'], data['t'][0], data['w_vk_vk_i'], \
                                            data['w_var'], data['v_vk_vk_i'], data['v_var'], data['rho_i_pj_i'], \
                                            data['y_k_j'], data['y_var'], data['C_c_v'], data['rho_v_c_v'], data['fu'][
                                                0, 0], \
                                            data['fv'][0, 0], data['cu'][0, 0], data['cv'][0, 0], data['b'][0, 0]

        self.M = 20  # number of landmarks
        self.K = k2 - k1 + 1
        self.delta_t = np.array([tp1 - t for t, tp1 in zip(self.t[k1:k2], self.t[k1 + 1:k2 + 1])])
        self.twist_nominal = np.concatenate((self.v_vk_vk_i[:, k1:k2 + 1], self.w_vk_vk_i[:, k1:k2 + 1]), axis=0)

        self.twist_perturbation = np.zeros_like(self.twist_nominal)
        self.twist_perturbation[:, 0] = np.random.normal(0,
                                                         np.sqrt([1e-4] * 6)).ravel()  # process noise in motion model
        for k, t in enumerate(self.delta_t):
            self.twist_perturbation[:, k + 1] = np.concatenate((np.random.normal(0, np.sqrt(self.v_var) * t),
                                                                np.random.normal(0, np.sqrt(self.w_var) * t)),
                                                               axis=0).ravel()

        # Pre-compute block-diagonal process noise for each step (k index matches pose index)
        self.Qk = np.zeros((k2 - k1 + 1, 6, 6))
        self.Qk[0] = np.eye(6)  
        for k, t in enumerate(self.delta_t):
            self.Qk[k + 1] = np.diag(np.concatenate((self.v_var, self.w_var), axis=0)) * (
                    t ** 2)  
        self.Rk = np.diag(self.y_var.ravel())
        W = block_diag(*([qk for qk in self.Qk] + [self.Rk] * (self.K * self.M)))
        indices_diagonal = np.diag_indices(W.shape[0])
        row_Winv = np.array(indices_diagonal[0])
        col_Winv = np.array(indices_diagonal[1])
        data_Winv = 1 / W[indices_diagonal]
        self.Winv = csc_matrix((data_Winv, (row_Winv, col_Winv)), shape=W.shape)

        self.Tcv = RpToTrans(self.C_c_v, -(self.C_c_v @ self.rho_v_c_v).ravel())  # moving frame to camera frame
        self.r_i_vk_i = self.r_i_vk_i[:, k1:k2 + 1]

        self.C_vk_i = [
            so3op.vec2rot(self.theta_vk_i[:, k].reshape((3, 1))).T
            for k in range(k1, k2 + 1)]  # ground truth
        self.T_vk_i = [RpToTrans(C, (-C @ r).T) for C, r in
                       zip(self.C_vk_i, self.r_i_vk_i.T)] 
        self.y_k_j = self.y_k_j[:, k1:k2 + 1, :]

        self.Top_vk_i = np.zeros_like(self.T_vk_i)  # nominal kinematics
        self.Top_vk_i[0] = self.T_vk_i[0] if dead_reckon_init is None else dead_reckon_init
        self.XI_k = np.zeros_like(self.Top_vk_i)
        self.delta_xi_k = np.zeros_like(self.twist_perturbation)  # perturbation kinematics

        # initial guess for gauss newton with dead reckoning
        for k, t in enumerate(self.delta_t):
            self.XI_k[k + 1] = TransInv(se3op.vec2tran(self.twist_nominal[:, k].reshape((6, 1)) * t))
            self.Top_vk_i[k + 1] = self.XI_k[k + 1] @ self.Top_vk_i[k]  # nominal kinematics
            self.delta_xi_k[:, k + 1] = se3op.tranAd(self.XI_k[k + 1]) @ self.delta_xi_k[:, k] \
                                        + self.twist_perturbation[:, k]  # perturbation kinematics

        print("Init Done")

    def solve(self):
        """Run Gauss-Newton iterations to estimate the vehicle trajectory."""

        # ax = self.handy_plot_before()

        threshold = 1e-4
        x_prev = None
        for iii in range(20):

            # Propagation residuals and Jacobians (motion model)
            e_vk_op = np.zeros((6, self.k2 - self.k1 + 1))
            Ek = np.zeros((self.k2 - self.k1 + 1, 6, 6))
            Fkm1 = np.zeros((self.k2 - self.k1, 6, 6))
            for k in range(self.k2 - self.k1 + 1):

                if k == 0:
                    e_vk_op[:, 0] = se3op.tran2vec(self.T_vk_i[0] @ TransInv(self.Top_vk_i[0])).ravel()
                    Ek[0, :, :] = se3op.vec2jacinv(-e_vk_op[:, 0].reshape((6, 1)))  # close to identity
                    
                else:
                    e_vk_op[:, k] = se3op.tran2vec(
                        self.XI_k[k] @ self.Top_vk_i[k - 1] @ TransInv(self.Top_vk_i[k])).ravel()
                    Fkm1[k - 1, :, :] = se3op.vec2jacinv(-e_vk_op[:, k].reshape((6, 1))) @ se3op.tranAd(
                        self.Top_vk_i[k] @ TransInv(self.Top_vk_i[k - 1]))
                    Ek[k, :, :] = se3op.vec2jacinv(-e_vk_op[:, k].reshape((6, 1)))  # close to identity
                    
            e_vk_op_norm = np.linalg.norm(e_vk_op, axis=0).max()
            print("e_vk_op_norm: ", e_vk_op_norm)

            # Measurement residuals and Jacobians (stereo observations)
            e_y_kj_op = np.zeros((self.k2 - self.k1 + 1, 20, 4))
            Gkj = np.zeros((self.k2 - self.k1 + 1, 20, 4, 6))
            for k in range(self.k2 - self.k1 + 1):
                for j in range(20):
                    p_gt = self.Tcv @ self.T_vk_i[k] @ np.append(self.rho_i_pj_i[:, j].reshape((3, 1)), [[1]],
                                                                 axis=0) 
                    sp = self.stereo_cam(p_gt).ravel()
                    if np.all(sp > 0) and sp[0] <= 640 and sp[2] <= 640 and sp[1] <= 480 and sp[
                        3] <= 480 and not np.all(self.y_k_j[:, k, j] == -1.0):
                        
                        p = self.Top_vk_i[k] @ np.append(self.rho_i_pj_i[:, j].reshape((3, 1)), [[1]], axis=0)
                        zjk = self.circle_dot(p)
                        assert np.allclose(zjk @ self.delta_xi_k[:, k].reshape((6, 1)),
                                           se3op.hat(self.delta_xi_k[:, k].reshape((6, 1))) @ p)
                        Gkj[k, j, :, :] = self.stereo_cam_jac(self.Tcv @ p) @ self.Tcv @ zjk
                        e_y_kj_op[k, j, :] = self.y_k_j[:, k, j] - self.stereo_cam(self.Tcv @ p).ravel()

            e_y_k_norm = np.linalg.norm(e_y_kj_op, axis=2).max(axis=1).max()
            print("e_y_k_norm: ", e_y_k_norm)

            e_y_k_op = e_y_kj_op.reshape((self.k2 - self.k1 + 1, 80))
            Gk = Gkj.reshape(((self.k2 - self.k1 + 1), 20 * 4, 6))

            e_xop = np.concatenate((e_vk_op.T.reshape((-1, 1)), e_y_k_op.reshape((-1, 1))), axis=0)

            G = block_diag(*[gk for gk in Gk])
            EF = block_diag(*[ek for ek in Ek])
            offset = 6
            for i, fk in enumerate(Fkm1):
                EF[(i + 1) * offset:(i + 2) * offset, i * offset:(i + 1) * offset] = -fk
            # Stack motion and measurement Jacobians
            H = vstack((EF, G))

            H = csc_matrix(H)
            A = H.T @ self.Winv @ H
            b = H.T @ self.Winv @ e_xop

            factor = cholesky(A)
            x = factor(b)
            print("max norm x: ", np.linalg.norm(x.reshape(-1, 6), axis=1).max())

            # update nominal kinematics
            for k in range(self.K):
                self.Top_vk_i[k] = se3op.vec2tran(x[6 * k:6 * (k + 1)].reshape(6, 1)) @ self.Top_vk_i[
                    k]

            if x_prev is None:
                x_prev = x
                continue
            else:
                diff_norm = np.linalg.norm(x.reshape(-1, 6) - x_prev.reshape(-1, 6), axis=1).max()
                x_prev = x
                print("diff norm: ", diff_norm)
                if diff_norm < threshold:
                    print(f"Early exit in {iii + 1} iterations")
                    break

        # Use the factorisation to approximate the posterior covariance (Laplace approximation)
        cov_matrix = factor.inv()  # laplace approximation of cov matrix for MAP
        cov_matrix = cov_matrix.toarray()
        diagonal_indices = np.diag_indices(cov_matrix.shape[0])
        self.uncertainty_envelope = np.sqrt(cov_matrix[diagonal_indices].reshape((-1, 6)))
        self.save_errors()

    def stereo_cam(self, p):  # left camera model
        """Project a homogeneous 3D point in the camera frame onto the stereo image plane."""
        # p is the 3D point in the camera frame
        z = p[2][0]
        return np.array([[self.fu / z, 0, self.cu / z, 0],
                         [0, self.fv / z, self.cv / z, 0],
                         [self.fu / z, 0, self.cu / z, -self.fu * self.b / z],
                         [0, self.fv / z, self.cv / z, 0]]) @ p  # 4x1

    def stereo_cam_jac(self, p):
        """Analytical Jacobian of the stereo projection model."""
        x, y, z = p[0][0], p[1][0], p[2][0]
        # input is the 3D point in the camera frame
        return np.array([[self.fu / z, 0, -self.fu * x / z ** 2, 0],
                         [0, self.fv / z, -self.fv * y / z ** 2, 0],
                         [self.fu / z, 0, self.b * self.fu / z ** 2 - self.fu * x / z ** 2, -self.b * self.fu / z],
                         [0, self.fv / z, -self.fv * y / z ** 2, 0]])

    def circle_dot(self, p):
        """Return the circle-dot operator used to map twists to homogeneous coordinates."""
        rho, eta = p[:3, 0], p[3, 0]
        p_circle_dot = np.zeros((4, 6))
        p_circle_dot[:3, :3] = eta * np.eye(3)
        p_circle_dot[:3, 3:] = -so3op.hat(rho.reshape((3, 1)))
        return p_circle_dot

    def save_errors(self,mode='5a'):
        """Persist estimated trajectories, ground truth, and error envelopes to disk."""

        translational_error = np.zeros((3, self.K))
        rotational_error = np.zeros((3, self.K))

        for k in range(self.K):
            Cop, rop = TransToRp(self.Top_vk_i[k])
            Cgt, rgt = TransToRp(self.T_vk_i[k])

            translational_error[:, k] = rop - rgt
            rotational_error[:, k] = so3op.hatinv(np.eye(3) - Cop @ Cgt.T).reshape((3,))

        np.save(f'data/{mode}_uncertainty_envelope.npy', self.uncertainty_envelope)
        np.save(f'data/{mode}_Top_vk_i.npy', self.Top_vk_i)
        np.save(f'data/{mode}_T_vk_i.npy', self.T_vk_i)
        np.save(f'data/{mode}_translational_error.npy', translational_error)
        np.save(f'data/{mode}_rotational_error.npy', rotational_error)
        print("errors saved")

    def plot_errors(self,mode='5a'):
        """Load saved errors from disk and produce summary plots."""

        translational_error = np.load(f'data/{mode}_translational_error.npy')
        rotational_error = np.load(f'data/{mode}_rotational_error.npy')
        self.uncertainty_envelope = np.load(f'data/{mode}_uncertainty_envelope.npy')

        np.clip(self.uncertainty_envelope, -0.1/3, 0.1/3, out=self.uncertainty_envelope)

        fig, axs = plt.subplots(3, 2, figsize=(20, 20), constrained_layout=True)
        # fig.suptitle('Estimation Errors')

        ax = axs[0, 0]
        ax.plot(range(self.k1, self.k2 + 1), 3 * self.uncertainty_envelope[:, 0], label=r'$+3 {\sigma}_{r_x}$',
                color='red')
        ax.plot(range(self.k1, self.k2 + 1), -3 * self.uncertainty_envelope[:, 0], label=r'$-3 {\sigma}_{r_x}$',
                color='red')
        ax.plot(range(self.k1, self.k2 + 1), translational_error[0, :], label=r'${\delta} r_x$')
        ax.legend()
        ax.set_xlabel('Timestep')
        ax.set_ylabel('Error (m)')
        ax.set_title('Translation Error in x Axis')

        ax = axs[1, 0]
        ax.plot(range(self.k1, self.k2 + 1), 3 * self.uncertainty_envelope[:, 1], label=r'$+3 {\sigma}_{r_y}$',
                color='red')
        ax.plot(range(self.k1, self.k2 + 1), -3 * self.uncertainty_envelope[:, 1], label=r'$-3 {\sigma}_{r_y}$',
                color='red')
        ax.plot(range(self.k1, self.k2 + 1), translational_error[1, :], label=r'${\delta} r_y$')
        ax.legend()
        ax.set_xlabel('Timestep')
        ax.set_ylabel('Error (m)')
        ax.set_title('Translation Error in y Axis')

        ax = axs[2, 0]
        ax.plot(range(self.k1, self.k2 + 1), 3 * self.uncertainty_envelope[:, 2], label=r'$+3 {\sigma}_{r_z}$',
                color='red')
        ax.plot(range(self.k1, self.k2 + 1), -3 * self.uncertainty_envelope[:, 2], label=r'$-3 {\sigma}_{r_z}$',
                color='red')
        ax.plot(range(self.k1, self.k2 + 1), translational_error[2, :], label=r'${\delta} r_z$')
        ax.legend()
        ax.set_xlabel('Timestep')
        ax.set_ylabel('Error (m)')
        ax.set_title('Translation Error in z Axis')

        ax = axs[0, 1]
        ax.plot(range(self.k1, self.k2 + 1), 3 * self.uncertainty_envelope[:, 3], label=r'$+3 {\sigma}_{\theta_x}$',
                color='red')
        ax.plot(range(self.k1, self.k2 + 1), -3 * self.uncertainty_envelope[:, 3], label=r'$-3 {\sigma}_{\theta_x}$',
                color='red')
        ax.plot(range(self.k1, self.k2 + 1), rotational_error[0, :], label=r'${\delta} {\theta}_x$')
        ax.legend()
        ax.set_xlabel('Timestep')
        ax.set_ylabel('Error (rad)')
        ax.set_title('Rotation Error in x Axis')

        ax = axs[1, 1]
        ax.plot(range(self.k1, self.k2 + 1), 3 * self.uncertainty_envelope[:, 4], label=r'$+3 {\sigma}_{\theta_y}$',
                color='red')
        ax.plot(range(self.k1, self.k2 + 1), -3 * self.uncertainty_envelope[:, 4], label=r'$-3 {\sigma}_{\theta_y}$',
                color='red')
        ax.plot(range(self.k1, self.k2 + 1), rotational_error[1, :], label=r'${\delta} {\theta}_y$')
        ax.legend()
        ax.set_xlabel('Timestep')
        ax.set_ylabel('Error (rad)')
        ax.set_title('Rotation Error in y Axis')

        ax = axs[2, 1]
        ax.plot(range(self.k1, self.k2 + 1), 3 * self.uncertainty_envelope[:, 5], label=r'$+3 {\sigma}_{\theta_z}$',
                color='red')
        ax.plot(range(self.k1, self.k2 + 1), -3 * self.uncertainty_envelope[:, 5], label=r'$-3 {\sigma}_{\theta_z}$',
                color='red')
        ax.plot(range(self.k1, self.k2 + 1), rotational_error[2, :], label=r'$\delta \theta_z$')
        ax.legend()
        ax.set_xlabel('Timestep')
        ax.set_ylabel('Error (rad)')
        ax.set_title('Rotation Error in z Axis')

        # save figure and show plot
        plt.savefig(f'data/{mode}_estimation_errors.png')
        plt.show()

    def count_visible_landmarks(self, k):
        """Count landmarks projecting inside the stereo image bounds at timestep k."""

        cnt = 0
        for j in range(self.M):
            p = self.stereo_cam(
                self.Tcv @ self.T_vk_i[k] @ np.append(self.rho_i_pj_i[:, j].reshape((3, 1)), [[1]], axis=0)).ravel()

            if np.all(p > 0) and p[0] <= 640 and p[2] <= 640 and p[1] <= 480 and p[3] <= 480 and not np.all(
                    self.y_k_j[:, k, j] == -1.0):
                cnt += 1

        return cnt

    def plot_landmarks_hist(self):
        """Plot the histogram of the number of visible landmarks across the trajectory."""

        values = []
        for k in range(self.K):
            values.append(self.count_visible_landmarks(k))

        plt.hist(values, bins=range(0, 20))
        plt.show()

    def classify_landmarks(self, landmarks):
        """Separate timestep indices based on whether fewer than three landmarks are visible."""
        red_timesteps, green_timesteps, red_values, green_values = [], [], [], []
        for k in range(self.K):
            visible = self.count_visible_landmarks(k)
            if visible >= 3:
                green_timesteps.append(k)
                green_values.append(visible)
            else:
                red_timesteps.append(k)
                red_values.append(visible)
        return red_values, green_values, red_timesteps, green_timesteps

    def plot_landmarks(self):
        """Visualise the number of visible landmarks per timestep and save the figure."""

        # Counting visible landmarks at each timestep
        red_values, green_values, red_timesteps, green_timesteps = self.classify_landmarks(self.y_k_j)

        print("Number of timesteps with <3 visible landmarks: ", len(red_timesteps))

        # Plotting the visible landmarks
        plt.figure(figsize=(10, 6))
        plt.plot(red_timesteps, red_values, 'ro', label='Visible landmarks (<3)', markersize=1)
        plt.plot(green_timesteps, green_values, 'go', label='Visible landmarks (>=3)', markersize=1)

        plt.xlabel('Timestep (t_k)')
        plt.ylabel('Number of Visible Landmarks (M_k)')
        plt.title('Number of Visible Landmarks at Each Timestep')
        plt.legend()

        plt.tight_layout()
        plt.savefig(f'data/landmark_visibility.png')
        plt.show()

    def handy_plot_before(self):
        """Generate a basic 3D plot of the dead-reckoned trajectory before optimisation."""

        state = np.array([0, 0, 0])
        x = np.zeros(self.delta_t.shape[0] + 1, dtype=np.float64)
        y = np.zeros_like(x)
        z = np.zeros_like(x)

        ax = plt.figure().add_subplot(projection='3d')

        # plotting dots
        ax.scatter(self.rho_i_pj_i[0, :], self.rho_i_pj_i[1, :], self.rho_i_pj_i[2, :], color='red')

        i = 0
        Ts = self.Top_vk_i
        for trans in Ts:
            R, p = TransToRp(trans)
            new_p = -R.T @ p
            new_state = R @ state + new_p
            x[i] = new_state[0]
            y[i] = new_state[1]
            z[i] = new_state[2]
            i += 1

        # print(x)
        ax.plot(x, y, z, color='blue', linewidth=0.1)
        return ax

    def handy_plot_after(self, ax):
        """Overlay the optimised trajectory on an existing 3D plot."""

        state = np.array([0, 0, 0])
        x = np.zeros(self.delta_t.shape[0] + 1, dtype=np.float64)
        y = np.zeros_like(x)
        z = np.zeros_like(x)

        i = 0
        Ts = self.Top_vk_i
        for trans in Ts:
            R, p = TransToRp(trans)
            new_p = -R.T @ p
            new_state = R @ state + new_p
            # if i == 0:
            #     print("GT state at k=0",new_state)
            #     print(trans@np.array([[0],[0],[0],[1]]))
            x[i] = new_state[0]
            y[i] = new_state[1]
            z[i] = new_state[2]
            i += 1

        ax.plot(x, y, z, color='red', linewidth=0.1)
        ax.set_xlabel('$x$')
        ax.set_ylabel('$y$')
        ax.set_zlabel('$z$')
        ax.azim = 30
        ax.dist = 10
        ax.elev = 30

        # save figure and show plot
        plt.savefig(f'data/handy_plot.png')
        plt.show()

    def traj_plot(self, mode='GT', offline=True):  # GT or motion model
        """Plot ground-truth and/or estimated trajectories in 3D and save to disk."""

        if offline:
            self.load_T()

        ax = plt.figure(figsize=(10, 10)).add_subplot(projection='3d')

        # plotting dots
        ax.scatter(self.rho_i_pj_i[0, :], self.rho_i_pj_i[1, :], self.rho_i_pj_i[2, :], color='red')
        colors = ['green', 'blue']

        for cidx, Ts in enumerate([("GT", self.T_vk_i), ("DeadReckon", self.Top_vk_i)]):
            label, Ts = Ts

            state = np.array([0, 0, 0])
            x = np.zeros(self.delta_t.shape[0] + 1, dtype=np.float64)
            y = np.zeros_like(x)
            z = np.zeros_like(x)

            if mode == label or mode == 'both':
                i = 0
                for trans in Ts:
                    R, p = TransToRp(trans)
                    new_p = -R.T @ p
                    new_state = R @ state + new_p
                    x[i] = new_state[0]
                    y[i] = new_state[1]
                    z[i] = new_state[2]
                    i += 1

                ax.plot(x, y, z, color=colors[cidx], linewidth=0.2)
        ax.set_xlabel('$x$')
        ax.set_ylabel('$y$')
        ax.set_zlabel('$z$')
        ax.azim = 30
        ax.dist = 10
        ax.elev = 30

        # save figure and show plot
        plt.savefig(f'data/{mode}_trajectory.png')
        plt.show()

    def traj_anim(self, mode='GT'):
        """Create a simple animation of the requested trajectory mode."""

        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, projection='3d')
        x = np.zeros(self.delta_t.shape[0] + 1, dtype=np.float64)
        y = np.zeros_like(x)
        z = np.zeros_like(x)

        def init_func():
            pass

        def update_func(k):
            plt.cla()
            plt.title(f'k={k+self.k1}/{self.k2}')
            print(f'k={k+self.k1}/{self.k2}')

            Ts = self.T_vk_i if mode == 'GT' else self.Top_vk_i
            rot, p = TransToRp(Ts[k])
            p = -rot.T @ p
            vectors = rot

            ax.scatter(self.rho_i_pj_i[0, :], self.rho_i_pj_i[1, :], self.rho_i_pj_i[2, :], color='red')

            ax.scatter(p[0], p[1], p[2], color='black')
            colors = ['r', 'g', 'b']
            for i in range(len(vectors)):
                x[k] = p[0]
                y[k] = p[1]
                z[k] = p[2]
                ax.quiver(p[0], p[1], p[2],
                          vectors[i][0], vectors[i][1], vectors[i][2],
                          color=colors[i], length=0.3)

            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
            ax.azim = 30
            ax.dist = 10
            ax.elev = 30
            ax.set_xlim3d(0, 3.5)
            ax.set_ylim3d(0, 3.5)
            ax.set_zlim3d(0, 1.5)
            ax.invert_xaxis()
            ax.invert_yaxis()

        anim = animation.FuncAnimation(fig, update_func, init_func=init_func,
                                       frames=(self.k2 - self.k1 + 1), interval=100)

        anim.save(f'{mode}.mp4', writer='ffmpeg')

    def load_T(self,mode='5a'):
        """Restore previously saved trajectories for offline visualisation."""
        self.T_vk_i = np.load(f'data/{mode}_T_vk_i.npy')
        self.Top_vk_i = np.load(f'data/{mode}_Top_vk_i.npy')


if __name__ == '__main__':
    # drone_kf = DroneKF(dead_reckon_init=None,k1=0,k2=1899) # complete data
    drone_kf = DroneKF(dead_reckon_init=None,k1=1215,k2=1714) # partial data

    drone_kf.solve()
    drone_kf.save_errors(mode='5a')
    drone_kf.plot_errors(mode='5a')
    drone_kf.traj_plot(mode='both')

    drone_kf.plot_landmarks()

    # drone_kf.load_T()
    # drone_kf.traj_anim(mode='estimation')
