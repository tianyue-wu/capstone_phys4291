#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Apr  3 16:47:03 2026

@author: wutianyue
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from dataclasses import dataclass

@dataclass
class Plateau:
    """Magnet height plateau information"""
    first_idx: int
    last_idx: int
    magnet_height: float
    duration: float

# Detect plateau
def detect_plateaus(filename, mag_z, smooth_window=200, threshold=1e-4):
    """
    Detect plateaus in magnet height data.
    
    Parameters:
    -----------
    magnet_z : ndarray
        Magnet z-position (mm) over time
    smooth_window : int
        Window for smoothing
    threshold : float
        Threshold for detecting movement (mm/frame)
    
    Returns:
    --------
    List of Plateau objects
    """
    data = np.loadtxt(filename, delimiter=None)
    magnet_z = data[:, mag_z]
    
    # Smooth the magnet position
    if len(magnet_z) > smooth_window:
        z_smooth = signal.savgol_filter(magnet_z, smooth_window, 2)
    else:
        z_smooth = magnet_z
    
    # Compute derivative
    dz = np.gradient(z_smooth)
    dz_smooth = signal.savgol_filter(dz, min(smooth_window//2, len(dz)-1), 2)
    
    # Find plateaus (where |dz| < threshold)
    is_plateau = np.abs(dz_smooth) < threshold
    
    # Find contiguous regions
    plateaus = []
    start = None
    
    for i, is_plat in enumerate(is_plateau):
        if is_plat and start is None:
            start = i
        elif not is_plat and start is not None:
            if i - start > 100:  # Minimum plateau length
                plateaus.append(Plateau(
                    first_idx=start,
                    last_idx=i-1,
                    magnet_height=np.mean(z_smooth[start:i]),
                    duration=i-start
                ))
            start = None
    
    # Check if ending in plateau
    if start is not None and len(magnet_z) - start > 100:
        plateaus.append(Plateau(
            first_idx=start,
            last_idx=len(magnet_z)-1,
            magnet_height=np.mean(z_smooth[start:]),
            duration=len(magnet_z)-start
        ))
    
    return plateaus

def plot_motor(filename):
    data = np.loadtxt(filename, delimiter=None)
    t = data[:, 1]/1000
    d = data[:, 2]
    
    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(t, d, '-b', linewidth=2, marker='o', markersize=4)
    # plt.ylim(-1.8, -1.2)
    plt.xlabel("time (s)")
    plt.ylabel("d (mm)")
    plt.title("Motor height d (mm) vs time")
    plt.show()

# Method 1: Using numpy.loadtxt (simplest for numeric data)
def plot_z(filename, t_col, z_col, z_ref=None):
    # Load data from file
    data = np.loadtxt(filename, delimiter=None)
    
    # Extract columns
    t = data[:, t_col]/1000
    z_raw = data[:, z_col]
    z_ref = data[:, z_ref]
    from scipy.ndimage import uniform_filter1d
    Nsmooth = 100

    # Option A: Using uniform_filter1d (recommended, fast)
    z_smooth = uniform_filter1d(z_ref, size=Nsmooth, mode='nearest')
    
    z_min = np.min(z_smooth)
    z = z_raw - z_min
    
    # Correction for negative data
    z_raw_min = np.min(z_raw)   
    if z_raw_min < z_min:
        z_minim = np.min(z)
        z = z -z_minim
    
    # Create plot
    plt.figure(figsize=(10, 6))
    plt.plot(t, z, '-b', linewidth=2, marker='o', markersize=4)
    plt.plot(t, z_raw, '-g', linewidth=2, marker='o', markersize=4)
    plt.plot(t, z_ref, '-y', linewidth=2, marker='o', markersize=4)
    # plt.ylim(-1.8, -1.2)
    plt.xlabel("time(s)")
    plt.ylabel("z (um)")
    plt.title("z (um) vs time")
    plt.show()
    
    return z
    
def plot_y(filename, t_col, y_col, y_ref):
    data = np.loadtxt(filename, delimiter=None)
    t = data[:, t_col]/1000
    y_raw = data[:, y_col]
    y_ref = data[:, y_ref]
    y = (y_raw - np.mean(y_raw))-(y_ref - np.mean(y_ref))
    
    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(t, y, '-b', linewidth=2, marker='o', markersize=4, label='Corrected position')
    plt.plot(t, y_raw - np.mean(y_raw), '-g', linewidth=2, marker='o', markersize=4, label='Raw position')
    plt.plot(t, y_ref - np.mean(y_ref), '-y', linewidth=2, marker='o', markersize=4, label='Reference')
    # plt.ylim(-1.8, -1.2)
    plt.xlabel("time (s)")
    plt.ylabel("y (um)")
    plt.title("y (um) vs time")
    plt.legend()
    plt.show()
    
    return y
    
def y_variance(filename, motor_file):
    # y = plot_y(filename, 1, 3, 6)   # for test 14 only
    # z = plot_z(filename, 1, 4, 7)   # for test 14 only
    y = plot_y(filename, 1, 5, 2)   # take x as y
    # y = plot_y(filename, 1, 6, 3)
    z = plot_z(filename, 1, 7, 4)
    plateaus = detect_plateaus(motor_file, 2)
    
    z_mean = []
    y_variance = []
    force = []
    
    for plateau in plateaus:
        z_mean = np.mean(z[plateau.first_idx:plateau.last_idx+1])
        y_var = np.var(y[plateau.first_idx:plateau.last_idx+1])
        y_variance.append(y_var*1000)
        #z_cal = 2
        #force.append(0.0041*(z_cal/y_var))
        force.append(0.0041*(z_mean/y_var))
        
    #print(y_variance)
    print(force)
    return force

def plot_variance(filename, x_col, z_col, delimiter=None):
    # Load data from file
    data = np.loadtxt(filename, delimiter=delimiter)
    
    # Extract columns
    x_data = data[:, x_col]
    z_data = data[:, z_col]
    
    vrange = 50
    # x_var = []
    # z_mean = []
    force_var = []
    for i in range(len(x_data) - vrange + 1):
        window_x = x_data[i:i+vrange]
        # x_var.append(np.var(window_x))
        window_z = z_data[i:i+vrange]
        # z_mean.append(np.mean(window_z))
        force_var.append((np.mean(window_z)+2)/np.var(window_x))
    
    # Create x-axis for rolling variance
    plt.figure(figsize=(10, 6))
    x_vals = range(vrange-1, len(x_data))
    # force_var = z_mean/x_var
    plt.plot(x_vals, force_var, 'r-', linewidth=2, marker='o', markersize=4)
    plt.xlabel("time(s)")
    plt.ylabel("x variance")
    plt.title("x variance vs time")
    plt.grid(True, alpha=0.3)
    plt.show()
'''    
def by_force_variance(filename, x_col, z_col, delimiter=None):
    # Load data from file
    data = np.loadtxt(filename, delimiter=delimiter)
    
    # Extract columns
    x_data = data[:, x_col]
    z_data = data[:, z_col]
    
    vrange = 3000
    # x_var = []
    # z_mean = []
    force_var = []
    i = 0
    while i < 3:
        window_x = x_data[vrange*i+100:vrange*i+vrange]
        # x_var.append(np.var(window_x))
        window_z = z_data[vrange*i+100:vrange*i+vrange]
        # z_mean.append(np.mean(window_z))
        force_var.append((np.mean(window_z)+2)/np.var(window_x))
        i = i+1
    
    print(force_var)
'''
def calibration(filename, motor_file):    
    forces = y_variance(filename, motor_file)
    plateaus = detect_plateaus(motor_file, 2)
    heights = []
    for plateau in plateaus:
        heights.append(plateau.magnet_height)
    
    forces = np.array(forces)
    heights = np.array(heights)
    
    # Double exponential fit: F = F0 + A1*exp(-h/λ1) + A2*exp(-h/λ2)
    def double_exp(h, F0, A1, lam1, A2, lam2):
        return F0 + A1 * np.exp(-h/lam1) + A2 * np.exp(-h/lam2)
    
    # Initial guesses
    F0_guess = min(forces)  # Baseline force at large distance
    A1_guess = (max(forces) - min(forces)) * 0.7  # First amplitude
    lam1_guess = 0.5  # First decay length (mm)
    A2_guess = (max(forces) - min(forces)) * 0.3  # Second amplitude
    lam2_guess = 2.0  # Second decay length (mm)
    
    p0 = [F0_guess, A1_guess, lam1_guess, A2_guess, lam2_guess]
    
    # Bounds: all parameters positive, decay lengths between 0.1 and 5 mm
    bounds = (
        [0, 0, 0.1, 0, 0.1],      # Lower bounds
        [np.inf, np.inf, 5, np.inf, 5]  # Upper bounds
    )
    
    from scipy import optimize
    
    try:
        # Perform the fit
        popt, pcov = optimize.curve_fit(double_exp, heights, forces, p0=p0, bounds=bounds)
        
        # Calculate R-squared
        residuals = forces - double_exp(heights, *popt)
        ss_res = np.sum(residuals**2)
        ss_tot = np.sum((forces - np.mean(forces))**2)
        r_squared = 1 - (ss_res / ss_tot)
        
        # Generate smooth curve for plotting
        h_smooth = np.linspace(min(heights), max(heights), 200)
        f_smooth = double_exp(h_smooth, *popt)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        '''
        # Plot data points
        ax.semilogy(heights, forces, 'bo', markersize=8, 
                    label='Experimental data', alpha=0.7)
            
        # Plot fit
        ax.semilogy(h_smooth, f_smooth, 'r-', linewidth=2, 
                    label=f'Double exponential fit (R²={r_squared:.3f})')
        '''
        
        # Plot data points (regular scale)
        ax.plot(heights, forces, 'bo', markersize=8, 
                label='Experimental data', alpha=0.7)
        
        # Plot fit (regular scale)
        ax.plot(h_smooth, f_smooth, 'r-', linewidth=2, 
                label=f'Double exponential fit (R²={r_squared:.3f})')
            
        # Plot individual exponential components (optional)
        if False:  # Set to True to show components
            component1 = popt[0] + popt[1] * np.exp(-h_smooth/popt[2])
            component2 = popt[0] + popt[3] * np.exp(-h_smooth/popt[4])
            ax.semilogy(h_smooth, component1, 'g--', linewidth=1, alpha=0.5)
            ax.semilogy(h_smooth, component2, 'm--', linewidth=1, alpha=0.5)
            
        ax.set_xlabel('Magnet Height (mm)', fontsize=12)
        ax.set_ylabel('Force (pN)', fontsize=12)
        ax.set_title('Force vs Magnet Distance', fontsize=14)
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
            
        # Add text box with fit parameters
        textstr = f'F₀ = {popt[0]:.2f} pN\n'
        textstr += f'A₁ = {popt[1]:.2f} pN, λ₁ = {popt[2]:.3f} mm\n'
        textstr += f'A₂ = {popt[3]:.2f} pN, λ₂ = {popt[4]:.3f} mm'
        # textstr += f'R² = {r_squared:.3f}'
            
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        ax.text(0.63, 0.95, textstr, transform=ax.transAxes, fontsize=10,
                   verticalalignment='top', bbox=props)
            
        # plt.tight_layout()            
        # plt.savefig(save_plot, dpi=150, bbox_inches='tight')
        # print(f"Plot saved to: {save_plot}")
            
        plt.show()
        
        # Return results
        return {
            'F0_pN': popt[0],
            'A1_pN': popt[1],
            'lambda1_mm': popt[2],
            'A2_pN': popt[3],
            'lambda2_mm': popt[4],
            'parameters': popt,
            'covariance': pcov,
            'r_squared': r_squared,
            'n_points': len(heights),
            'height_range_mm': (min(heights), max(heights)),
            'force_range_pN': (min(forces), max(forces))
        }
        
    except Exception as e:
        print(f"Double exponential fit failed: {e}")
        return None

def calibration_m2(filename, motor_file):    
    forces = y_variance(filename, motor_file)
    plateaus = detect_plateaus(motor_file, 2)
    heights = []
    for plateau in plateaus:
        heights.append(plateau.magnet_height)
    
    forces = np.array(forces)
    heights = np.array(heights)
    
    # Double exponential fit: F = F0 + A1*exp(-h/λ1) + A2*exp(-h/λ2)
    def double_exp(h, C, A1, lam1, A2, lam2):
        return C * (A1 * np.exp(-h/lam1) + A2 * np.exp(-h/lam2))
    
    # Initial guesses
    C_guess = 1  # Baseline force at large distance
    A1_guess = (max(forces) - min(forces)) * 0.7  # First amplitude
    lam1_guess = 0.5  # First decay length (mm)
    A2_guess = (max(forces) - min(forces)) * 0.3  # Second amplitude
    lam2_guess = 2.0  # Second decay length (mm)
    
    p0 = [C_guess, A1_guess, lam1_guess, A2_guess, lam2_guess]
    
    # Bounds: all parameters positive, decay lengths between 0.1 and 5 mm
    bounds = (
        [0, 0, 0.1, 0, 0.1],      # Lower bounds
        [np.inf, np.inf, 5, np.inf, 5]  # Upper bounds
    )
    
    from scipy import optimize
    
    try:
        # Perform the fit
        popt, pcov = optimize.curve_fit(double_exp, heights, forces, p0=p0, bounds=bounds)
        
        # Calculate R-squared
        residuals = forces - double_exp(heights, *popt)
        ss_res = np.sum(residuals**2)
        ss_tot = np.sum((forces - np.mean(forces))**2)
        r_squared = 1 - (ss_res / ss_tot)
        
        # Generate smooth curve for plotting
        h_smooth = np.linspace(min(heights), max(heights), 200)
        f_smooth = double_exp(h_smooth, *popt)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        '''
        # Plot data points
        ax.semilogy(heights, forces, 'bo', markersize=8, 
                    label='Experimental data', alpha=0.7)
            
        # Plot fit
        ax.semilogy(h_smooth, f_smooth, 'r-', linewidth=2, 
                    label=f'Double exponential fit (R²={r_squared:.3f})')
        '''
        
        # Plot data points (regular scale)
        ax.plot(heights, forces, 'bo', markersize=8, 
                label='Experimental data', alpha=0.7)
        
        # Plot fit (regular scale)
        ax.plot(h_smooth, f_smooth, 'r-', linewidth=2, 
                label=f'Double exponential fit (R²={r_squared:.3f})')
            
        # Plot individual exponential components (optional)
        if False:  # Set to True to show components
            component1 = popt[0] + popt[1] * np.exp(-h_smooth/popt[2])
            component2 = popt[0] + popt[3] * np.exp(-h_smooth/popt[4])
            ax.semilogy(h_smooth, component1, 'g--', linewidth=1, alpha=0.5)
            ax.semilogy(h_smooth, component2, 'm--', linewidth=1, alpha=0.5)
            
        ax.set_xlabel('Magnet Height (mm)', fontsize=12)
        ax.set_ylabel('Force (pN)', fontsize=12)
        ax.set_title('Force vs Magnet Distance (Method 2)', fontsize=14)
        ax.legend(loc='best')
        # ax.grid(True, alpha=0.3)
            
        # Add text box with fit parameters
        textstr = f'C = {popt[0]:.2f} \n'
        textstr += f'A₁ = {popt[1]:.2f} pN, λ₁ = {popt[2]:.3f} mm\n'
        textstr += f'A₂ = {popt[3]:.2f} pN, λ₂ = {popt[4]:.3f} mm\n'
        textstr += f'R² = {r_squared:.3f}'
            
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax.text(0.5, 0.95, textstr, transform=ax.transAxes, fontsize=10,
                   verticalalignment='top', bbox=props)
            
        # plt.tight_layout()            
        # plt.savefig(save_plot, dpi=150, bbox_inches='tight')
        # print(f"Plot saved to: {save_plot}")
            
        plt.show()
        
        # Return results
        return {
            'C': popt[0],
            'A1_pN': popt[1],
            'lambda1_mm': popt[2],
            'A2_pN': popt[3],
            'lambda2_mm': popt[4],
            'parameters': popt,
            'covariance': pcov,
            'r_squared': r_squared,
            'n_points': len(heights),
            'height_range_mm': (min(heights), max(heights)),
            'force_range_pN': (min(forces), max(forces))
        }
        
    except Exception as e:
        print(f"Double exponential fit failed: {e}")
        return None

#print(detect_plateaus("/Users/wutianyue/Downloads/240207_test_1_motors.txt", 2))

#plot_y("/Users/wutianyue/Downloads/MT data/260430_test3_zlut_2.txt", 1, 6, 3)
#plot_z("/Users/wutianyue/Downloads/MT data/260430_test1_zlut_4.5.txt", 1, 7, 4)
#plot_motor("/Users/wutianyue/Downloads/MT data/260430_test3_zlut_2_motors.txt")

# special arrangement for test 14
#plot_y("/Users/wutianyue/Downloads/240207_test_14.txt", 1, 3, 6)
#plot_z("/Users/wutianyue/Downloads/240207_test_14.txt", 1, 4, 7)
#calibration("/Users/wutianyue/Downloads/240207_test_14.txt", "/Users/wutianyue/Downloads/240207_test_14_motors.txt")

#plot_y("/Users/wutianyue/Downloads/240207_test_18.txt", 1, 6, 3)
plot_z("/Users/wutianyue/Downloads/240207_test_18.txt", 1, 7, 4)
#plot_motor("/Users/wutianyue/Downloads/240207_test_14_motors.txt")

#y_variance("/Users/wutianyue/Downloads/240207_test_14.txt", "/Users/wutianyue/Downloads/240207_test_14_motors.txt")
#y_variance("/Users/wutianyue/Downloads/MT data/260430_test3_zlut_2.txt", "/Users/wutianyue/Downloads/MT data/260430_test3_zlut_2_motors.txt")
#calibration("/Users/wutianyue/Downloads/240207_test_15.txt", "/Users/wutianyue/Downloads/240207_test_15_motors.txt")
#calibration("/Users/wutianyue/Downloads/MT data/260430_test3_zlut_2.txt", "/Users/wutianyue/Downloads/MT data/260430_test3_zlut_2_motors.txt")
#calibration_m2("/Users/wutianyue/Downloads/240207_test_10.txt", "/Users/wutianyue/Downloads/240207_test_10_motors.txt")

#plot_z("/Users/wutianyue/Downloads/240207_test_8.txt", 1, 3)
#plot_z("/Users/wutianyue/Downloads/240207_test_8.txt", 1, 6)
#plot_z("/Users/wutianyue/Downloads/240207_test_8_motors.txt", 1, 2)
#plot_z("/Users/wutianyue/Downloads/240207_test_8.txt", 1, 4)
#plot_variance("/Users/wutianyue/Downloads/240207_test_8.txt", 3, 4)

#by_force_variance("/Users/wutianyue/Downloads/240207_test_7.txt", 3, 4)
