#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr 16 12:35:26 2026

@author: wutianyue
"""

import numpy as np
import pandas as pd
from scipy import optimize, signal, integrate, stats
from scipy.fft import fft, fftfreq
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional
from enum import Enum

class Constants:
    k_B = 1.380649e-23  # Boltzmann constant (J/K)
    T = 293.15  # Temperature (K) - 20°C
    kT = 4.114  # pN·nm at 298 K (4.114e-3 pN·μm, but we use nm for precision)
    kT_um = kT / 1000  # pN·μm (0.004114 pN·μm)
    ETA_WATER = 0.001  # Pa·s = N·s/m² = pN·s/μm²

    BEAD_RADIUS_UM = 1.4  # μm
    BEAD_RADIUS_NM = 1400  # nm

    VISCOSITY = 0.001  # Pa·s = pN·s/μm²
    WLC_COEFFS = [1, -0.5164228, -2.737418, 16.07497, -38.87607, 39.49944, -14.17718]

@dataclass
class BeadData:
    """Container for bead tracking data"""
    time: np.ndarray
    x: np.ndarray  # μm
    y: np.ndarray  # μm
    z: np.ndarray  # μm
    magnet_z: Optional[np.ndarray] = None  # mm
    
@dataclass
class CalibrationResult:
    """Results from force calibration"""
    force_pN: float
    kappa_pN_um: float  # Trap stiffness (pN/μm)
    alpha_pNs_um: float  # Drag coefficient (pN·s/μm)
    corner_freq_Hz: float
    method: str
    fit_quality: float = 0.0

@dataclass
class Plateau:
    """Magnet height plateau information"""
    first_idx: int
    last_idx: int
    magnet_height: float  # mm
    duration: float  # seconds

class ForceCalibration:
    
    def __init__(self, bead_radius_um: float = Constants.BEAD_RADIUS_UM):
        """
        Initialize calibrator.
        
        Parameters:
        -----------
        bead_radius_um : float
            Bead radius in micrometers (1.4 for M270, 0.5 for MyOne)
        """
        self.bead_radius_um = bead_radius_um
        self.kT = Constants.kT_um  # pN·μm
        
    # ------------------------------------------------------------------------
    # Method 1: PSD (Power Spectral Density) with Maximum Likelihood
    # ------------------------------------------------------------------------
    
    def analytical_psd(self, alpha: float, kappa: float, fs: float, f: np.ndarray) -> np.ndarray:
        prefactor = 2 * self.kT * alpha / kappa**2
        num = 2 * alpha/kappa * fs * (np.sin(np.pi * f/fs)**2) * np.sinh(kappa/(alpha*fs))
        denom = np.cos(2 * np.pi * f/fs) - np.cosh(kappa/(alpha*fs))
        
        psd = prefactor * (1 + num/denom)
        return psd
    
    def compute_psd(self, trace: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Parameters:
        -----------
        trace : ndarray
            Bead position trace (μm)
        fs : float
            Sampling frequency (Hz)
        
        Returns:
        --------
        f : ndarray
            Frequency array (Hz)
        psd : ndarray
            Power spectral density (μm²/Hz)
        """
        n = len(trace)
        # Subtract mean and convert to single-sided PSD
        trace_detrended = trace - np.mean(trace)
        f = fftfreq(n, 1/fs)[:n//2]
        psd = (np.abs(fft(trace_detrended)[:n//2])**2) * (2/n/fs)
        
        # Remove DC component
        return f[1:], psd[1:]
    
    def _cost_psd(self, params: np.ndarray, f: np.ndarray, fs: float, psd_measured: np.ndarray) -> float:
        """Cost function for PSD maximum likelihood fitting"""
        alpha, kappa = params
        psd_model = self.analytical_psd(alpha, kappa, fs, f)
        
        # Avoid numerical issues
        psd_model = np.maximum(psd_model, 1e-20)
        psd_measured = np.maximum(psd_measured, 1e-20)
        
        # Negative log-likelihood cost
        cost = np.sum(psd_measured/psd_model + np.log(psd_model))
        return cost
    
    def calibrate_psd(self, trace: np.ndarray, fs: float, z_mean: float,
                      plot: bool = True) -> CalibrationResult:
        """
        Calibrate force using PSD method (Lansdorp & Saleh 2012).
        
        Parameters:
        -----------
        trace : ndarray
            Bead position trace (μm) - typically x or y fluctuation
        fs : float
            Sampling frequency (Hz)
        z_mean : float
            Mean extension (μm)
        plot : bool
            Whether to show diagnostic plot
        
        Returns:
        --------
        CalibrationResult object
        """
        # Compute PSD
        f, psd = self.compute_psd(trace, fs)
        
        # Estimate corner frequency for fitting range
        force_est = self.estimate_force_from_variance(z_mean, np.std(trace))
        fc_est = self.estimate_corner_frequency(force_est, z_mean)
        print(fc_est)
        
        # Fit only frequencies > fc_est/20
        # fit_mask = f > fc_est / 100
        fit_mask = f > 0.1
        f_fit = f[fit_mask]
        psd_fit = psd[fit_mask]
        
        if len(f_fit) < 10:
            raise ValueError("Not enough frequency points for PSD fit")
        
        # Initial guesses
        alpha_0 = 1e-5  # pN·s/μm
        kappa_0 = 4e-4  # pN/μm
        
        # Optimize
        try:
            result = optimize.minimize(
                self._cost_psd, [alpha_0, kappa_0],
                args=(f_fit, fs, psd_fit),
                method='Nelder-Mead'
            )
            alpha, kappa = result.x
            force = kappa * z_mean   # Get force here!
            
            # if plot:
            # self._plot_psd_fit(f, psd, f_fit, psd_fit, alpha, kappa, fs, force)
            
            # Troubleshoot PSD-Allan relation
            print(Constants.kT_um / kappa)
            
            print("PSD done!")
            
            return CalibrationResult(
                force_pN=force,
                kappa_pN_um=kappa,
                alpha_pNs_um=alpha,
                corner_freq_Hz=kappa/(2*np.pi*alpha),
                method='PSD',
                fit_quality=result.fun
            )
        except Exception as e:
            print(f"PSD fitting failed: {e}")
            return None
    
    # ------------------------------------------------------------------------
    # Method 2: Allan Variance
    # ------------------------------------------------------------------------
    
    def analytical_allan_variance(self, alpha: float, kappa: float, taus: np.ndarray) -> np.ndarray:
        """
        Theoretical Allan variance for overdamped bead.
        
        Parameters:
        -----------
        alpha : float
            Drag coefficient (pN·s/μm)
        kappa : float
            Trap stiffness (pN/μm)
        taus : ndarray
            Averaging times (s)
        
        Returns:
        --------
        avar : ndarray
            Allan variance (μm²)
        """
        fac = alpha / (kappa * taus)
        avar = 1 + 2*fac*np.exp(-1/fac) - fac/2*np.exp(-2/fac) - 3*fac/2
        avar = 2 * self.kT * fac / kappa * avar
        return avar
    
    def compute_allan_variance(self, trace: np.ndarray, fs: float, 
                                max_tau_factor: float = 0.25) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute Allan variance of a time trace.
        
        Parameters:
        -----------
        trace : ndarray
            Bead position trace (μm)
        fs : float
            Sampling frequency (Hz)
        max_tau_factor : float
            Maximum averaging time as fraction of total time
        
        Returns:
        --------
        taus : ndarray
            Averaging times (s)
        avar : ndarray
            Allan variance (μm²)
        """
        trace = trace - np.mean(trace)
        n = len(trace)
        dt = 1/fs   # frame interval: 1/110 = 9.1 ms
        
        max_tau = n * dt * max_tau_factor
        min_tau = dt
        
        # Logarithmically spaced taus
        taus = np.logspace(np.log10(min_tau), np.log10(max_tau), 50)
        
        avar = np.zeros_like(taus)
        
        for i, tau in enumerate(taus):
            m = int(tau / dt)   # How many frames in tau
            if m < 1 or m > n//2:
                avar[i] = np.nan
                continue
            
            n_blocks = n // m   # How many block in total with length tau
            if n_blocks < 2:
                avar[i] = np.nan
                continue
            
            # Block averages
            block_means = np.array([np.mean(trace[j*m:(j+1)*m]) for j in range(n_blocks)])
            
            # Allan variance = 0.5 * mean of squared differences
            avar[i] = 0.5 * np.mean(np.diff(block_means)**2)
        
        # Remove NaN values
        valid = ~np.isnan(avar)
        return taus[valid], avar[valid]
    
    def _cost_allan(self, params: np.ndarray, taus: np.ndarray, avar_measured: np.ndarray,
                    total_time: float) -> float:
        """Cost function for Allan variance fitting."""
        alpha, kappa = params
        avar_model = self.analytical_allan_variance(alpha, kappa, taus)
        
        avar_model = np.maximum(avar_model, 1e-20)
        avar_measured = np.maximum(avar_measured, 1e-20)
        
        eta = 0.5 * (total_time/taus - 1)  # Degrees of freedom weighting
        cost = np.sum(eta * (avar_measured/avar_model + np.log(avar_model)))
        return cost
    
    def calibrate_allan(self, trace: np.ndarray, fs: float, z_mean: float,
                        plot: bool = False) -> CalibrationResult:
        """
        Calibrate force using Allan variance method.
        
        Parameters:
        -----------
        trace : ndarray
            Bead position trace (μm)
        fs : float
            Sampling frequency (Hz)
        z_mean : float
            Mean extension (μm)
        plot : bool
            Whether to show diagnostic plot
        
        Returns:
        --------
        CalibrationResult object
        """
        total_time = len(trace) / fs   # number of frames * (1/fs)
        
        # Compute Allan variance
        taus, avar = self.compute_allan_variance(trace, fs)
        
        if len(taus) < 5:
            raise ValueError("Not enough tau points for Allan variance fit")
        
        # Initial guesses
        alpha_0 = 1e-5  # pN·s/μm
        kappa_0 = 4e-4  # pN/μm
        
        try:
            result = optimize.minimize(
                self._cost_allan, [alpha_0, kappa_0],
                args=(taus, avar, total_time),
                method='Nelder-Mead'
            )
            alpha, kappa = result.x
            # force = kappa * z_mean   # Get force here!
            force = kappa * z_mean / 2
            
            # if plot:
            # self._plot_allan_fit(taus, avar, alpha, kappa, force)
            
            # Troubleshoot PSD-Allan relation
            min_idx = np.argmin(avar)
            print(avar[min_idx])
            
            print("Allan done!")
            
            return CalibrationResult(
                force_pN=force,
                kappa_pN_um=kappa,
                alpha_pNs_um=alpha,
                corner_freq_Hz=kappa/(2*np.pi*alpha),
                method='Allan',
                fit_quality=result.fun
            )
        except Exception as e:
            print(f"Allan variance fitting failed: {e}")
            return None
    
    # ------------------------------------------------------------------------
    # Method 3: Spectral Analysis (te Velthuis et al. 2010)
    # ------------------------------------------------------------------------
    
    def compute_psd_integral(self, trace: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute integrated PSD for te Velthuis method.
        
        Returns:
        --------
        f : ndarray
            Frequency array (Hz)
        psd : ndarray
            Power spectral density (μm²/Hz)
        psd_integral : ndarray
            Cumulative integral of PSD (μm²)
        """
        trace_detrended = trace - np.mean(trace)
        n = len(trace_detrended)
        
        # Apply Hann window (preserve power with sqrt(8/3) factor)
        window = np.hanning(n) * np.sqrt(8/3)
        trace_windowed = trace_detrended * window
        
        # Compute PSD
        f = fftfreq(n, 1/fs)[:n//2]
        psd = (np.abs(fft(trace_windowed)[:n//2])**2) * (2/n/fs)
        
        # Remove DC
        f = f[1:]
        psd = psd[1:]
        
        # Compute integral
        psd_integral = integrate.cumulative_trapezoid(psd, f, initial=0)
        
        return f, psd, psd_integral
    
    def correct_aliasing_blurring(self, psd_raw: np.ndarray, f: np.ndarray, fs: float,
                                   alpha: float, kappa: float) -> np.ndarray:
        """
        Apply aliasing and blurring correction (te Velthuis method).
        
        Returns:
        --------
        psd_corrected : ndarray
            Corrected PSD (μm²/Hz)
        """
        fc = kappa / (2 * np.pi * alpha)
        
        # Blurring correction (sinc^2)
        c_blur = np.sinc(f/fs)**2
        
        # Aliasing correction (contributions from ±fs)
        c_alias = np.zeros_like(f)
        for n in [-1, 1]:
            f_now = f + n * fs
            lorentzian = self.kT / (2 * np.pi**2 * alpha) / (f_now**2 + fc**2)
            p_window = np.sinc(f_now/fs)**2
            c_alias += lorentzian * p_window
        
        # Correct
        psd_corrected = (psd_raw - c_alias) / c_blur
        return psd_corrected
    
    def calibrate_te_velthuis(self, trace: np.ndarray, fs: float, z_mean: float,
                               max_iter: int = 100, plot: bool = False) -> CalibrationResult:
        """
        Calibrate force using te Velthuis spectral method.
        
        Parameters:
        -----------
        trace : ndarray
            Bead position trace (μm)
        fs : float
            Sampling frequency (Hz)
        z_mean : float
            Mean extension (μm)
        max_iter : int
            Maximum iterations for convergence
        plot : bool
            Whether to show diagnostic plots
        
        Returns:
        --------
        CalibrationResult object
        """
        # Initial estimate
        force_est = self.estimate_force_from_variance(z_mean, np.std(trace))
        fc_est = self.estimate_corner_frequency(force_est, z_mean)
        
        # Compute initial PSD and integral
        f, psd_raw, psd_integral = self.compute_psd_integral(trace, fs)
        
        print(f.size, psd_raw.size, psd_integral.size)  # testing
        
        # Fit only above fc_est/10
        # fit_mask = f > fc_est / 5
        fit_mask = f > 0
        f_fit = f
        psd_integral_fit = psd_integral
        
        if len(f_fit) < 10:
            raise ValueError("Not enough frequency points for te Velthuis fit")
        
        forces = []
        alphas = []
        psd_corrected = psd_raw.copy()
        
        for iteration in range(max_iter):
            # Fit arctan to integral of PSD
            def arctan_model(params, freq):
                prefac, fc = params
                return prefac * np.arctan(freq / fc)
            
            p0 = [psd_integral_fit[-1], fc_est]
            print(p0)
            
            try:
                params, _ = optimize.curve_fit(arctan_model, f_fit, psd_integral_fit, p0=p0)
                prefac, fc = params
                print(params)
            except:
                print(f"Iteration {iteration}: Fit failed")
                break
            
            # Extract physical parameters
            alpha = self.kT / (2 * np.pi**2 * prefac * fc)  # pN·s/μm
            kappa = 2 * np.pi * fc * alpha  # pN/μm
            force = kappa * z_mean
            
            forces.append(force)
            alphas.append(alpha)
            
            # Check convergence
            if iteration > 0:
                if abs(force - forces[-2]) < 1e-2 and abs(alpha - alphas[-2]) < 1e-2:
                    break
            
            # Apply corrections for next iteration
            psd_corrected = self.correct_aliasing_blurring(psd_raw, f, fs, alpha, kappa)
            psd_integral = integrate.cumulative_trapezoid(psd_corrected, f, initial=0)
            psd_integral_fit = psd_integral[fit_mask]
        
        if len(forces) == 0:
            raise RuntimeError("te Velthuis calibration did not converge")
        
        force = forces[-1]
        kappa = force / z_mean
        alpha = alphas[-1]
        
        if plot:
            self._plot_te_velthuis_fit(f, psd_raw, psd_corrected, psd_integral, 
                                        force, fc, iteration+1)
        
        return CalibrationResult(
            force_pN=force,
            kappa_pN_um=kappa,
            alpha_pNs_um=alpha,
            corner_freq_Hz=fc,
            method='te_Velthuis',
            fit_quality=len(forces)  # Number of iterations
        )
    
    # ------------------------------------------------------------------------
    # Helper Methods
    # ------------------------------------------------------------------------
    
    def estimate_force_from_variance(self, z_mean: float, sigma: float) -> float:
        """
        Quick force estimate from real-space variance.
        F = kT * <z> / σ²
        """
        return self.kT * z_mean / (sigma ** 2)
    
    def estimate_corner_frequency(self, force: float, z_mean: float) -> float:
        """
        Estimate corner frequency from force and extension.
        f_c = F / (6πηR·L)
        """
        L = z_mean  # μm
        R = self.bead_radius_um  # μm
        eta = Constants.VISCOSITY  # pN·s/μm²
        
        fc = force / (6 * np.pi * eta * R * L)
        return max(fc, 0.1)  # Ensure reasonable minimum
    
    def calibrate_all_methods(self, trace: np.ndarray, fs: float, z_mean: float,
                               plot: bool = False) -> Dict[str, CalibrationResult]:
        results = {}
        
        # Variance estimate (quick reference)
        sigma = np.std(trace)
        results['variance_estimate'] = self.estimate_force_from_variance(z_mean, sigma)
        
        # Call PSD method
        try:
            results['PSD'] = self.calibrate_psd(trace, fs, z_mean, plot)
        except Exception as e:
            print(f"PSD method failed: {e}")
            results['PSD'] = None
        
        # Call Allan variance method
        try:
            results['Allan'] = self.calibrate_allan(trace, fs, z_mean, plot)
        except Exception as e:
            print(f"Allan method failed: {e}")
            results['Allan'] = None       
        '''
        # Call te Velthuis method
        try:
            results['te_Velthuis'] = self.calibrate_te_velthuis(trace, fs, z_mean, plot=plot)
        except Exception as e:
            print(f"te Velthuis method failed: {e}")
            results['te_Velthuis'] = None
        '''
        return results
    
    # ------------------------------------------------------------------------
    # Plotting Methods
    # ------------------------------------------------------------------------
    
    def _plot_psd_fit(self, f, psd, f_fit, psd_fit, alpha, kappa, fs, force):
        """Plot PSD with fit."""
        fig, ax = plt.subplots(figsize=(8, 6))
        
        ax.loglog(f, psd, 'b-', linewidth=1, label='Measured PSD')
        ax.loglog(f_fit, psd_fit, 'r-', linewidth=1.5, label='Fitted region')
        
        psd_model = self.analytical_psd(alpha, kappa, fs, f)
        ax.loglog(f, psd_model, 'k--', linewidth=2, label='ML fit')
        
        ax.set_xlabel('Frequency (Hz)', fontsize=12)
        ax.set_ylabel('PSD (μm²/Hz)', fontsize=12)
        ax.set_title(f'PSD Method: Force = {force:.2f} pN', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def _plot_allan_fit(self, taus, avar, alpha, kappa, force):
        """Plot Allan variance with fit."""
        fig, ax = plt.subplots(figsize=(8, 6))
        
        avar_model = self.analytical_allan_variance(alpha, kappa, taus)
        
        ax.loglog(taus, avar, 'bo', markersize=6, label='Measured AV')
        ax.loglog(taus, avar_model, 'r-', linewidth=2, label='ML fit')
        
        ax.set_xlabel('Averaging Time τ (s)', fontsize=12)
        ax.set_ylabel('Allan Variance (μm²)', fontsize=12)
        ax.set_title(f'Allan Variance Method: Force = {force:.2f} pN', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def _plot_te_velthuis_fit(self, f, psd_raw, psd_corrected, psd_integral, z_mean, force, fc, n_iter):
        """Plot te Velthuis calibration results."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Left: PSD before/after correction
        axes[0].loglog(f, psd_raw, 'b-', linewidth=1, label='Uncorrected PSD')
        axes[0].loglog(f, psd_corrected, 'r-', linewidth=1, label='Corrected PSD')
        
        # Lorentzian model
        lorentzian = Constants.kT_um / (2 * np.pi**2 * force/z_mean) / (f**2 + fc**2)
        axes[0].loglog(f, lorentzian, 'k--', linewidth=2, label='Lorentzian')
        
        axes[0].set_xlabel('Frequency (Hz)', fontsize=12)
        axes[0].set_ylabel('PSD (μm²/Hz)', fontsize=12)
        axes[0].set_title(f'PSD Correction (n_iter={n_iter})', fontsize=12)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Right: Integrated PSD with arctan fit
        axes[1].semilogx(f, psd_integral, 'b-', linewidth=2, label='Integrated PSD')
        arctan_fit = psd_integral[-1] * np.arctan(f/fc)
        axes[1].semilogx(f, arctan_fit, 'r--', linewidth=2, label='Arctan fit')
        
        axes[1].set_xlabel('Frequency (Hz)', fontsize=12)
        axes[1].set_ylabel('Integrated PSD (μm²)', fontsize=12)
        axes[1].set_title(f'te Velthuis Method: Force = {force:.2f} pN', fontsize=12)
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

class WormLikeChain:
    """Worm-like chain model for DNA force-extension fitting."""
    
    @staticmethod
    def force_extension(ext_um: np.ndarray, Lp_um: float, Lc_um: float, 
                        T: float = Constants.T) -> np.ndarray:
        """
        Calculate force from extension using 7-parameter WLC model.
        
        Parameters:
        -----------
        ext_um : ndarray
            DNA extension (μm)
        Lp_um : float
            Persistence length (μm) - typically 0.045 μm (45 nm) for dsDNA
        Lc_um : float
            Contour length (μm) - for 21 kbp: ~7.14 μm
        T : float
            Temperature (K)
        
        Returns:
        --------
        force_pN : ndarray
            Force (pN)
        """
        kT = Constants.k_B * T * 1e18  # pN·nm
        kT_um = kT / 1000  # pN·μm
        
        z_scaled = ext_um / Lc_um
        
        # Bouchiat 7-parameter interpolation
        force = 1 / (4 * (1 - z_scaled)**2) - 1/4
        
        for i, a in enumerate(Constants.WLC_COEFFS, 1):
            force += a * z_scaled**i
        
        return force * kT_um / Lp_um
    
    @staticmethod
    def fit_wlc(ext_um: np.ndarray, force_pN: np.ndarray, 
                Lp_init: float = 0.045, Lc_init: float = None,
                force_max: float = 65, force_min: float = 0) -> Tuple[float, float]:
        """
        Fit WLC model to force-extension data.
        
        Parameters:
        -----------
        ext_um : ndarray
            DNA extension (μm)
        force_pN : ndarray
            Force (pN)
        Lp_init : float
            Initial persistence length (μm)
        Lc_init : float
            Initial contour length (μm) - if None, use max extension
        force_max : float
            Maximum force to include in fit (pN)
        force_min : float
            Minimum force to include in fit (pN)
        
        Returns:
        --------
        Lp_um, Lc_um : Tuple[float, float]
            Fitted persistence and contour lengths
        """
        # Select data within force range
        mask = (force_pN >= force_min) & (force_pN <= force_max)
        # ext_fit = ext_um[mask]
        ext_fit = ext_um
        force_fit = force_pN[mask] # Actual force
        
        if len(ext_fit) < 5:
            raise ValueError("Not enough points for WLC fit")
        
        if Lc_init is None:
            Lc_init = np.max(ext_fit)
        
        def wlc_residuals(params, ext, force):
            Lp, Lc = params
            force_model = WormLikeChain.force_extension(ext, Lp, Lc)
            return force_model - force
        
        try:
            result = optimize.least_squares(
                wlc_residuals, [Lp_init, Lc_init],
                args=(ext_fit, force_fit),
                bounds=([0.000001, 0.5*Lc_init], [0.2, 1.5*Lc_init])
            )
            return result.x[0], result.x[1]
        except Exception as e:
            print(f"WLC fitting failed: {e}")
            return np.nan, np.nan
    
    @staticmethod
    def plot_fit(ext_um, force_pN, Lp_um, Lc_um, title="WLC Fit"):
        """Plot force-extension data with WLC fit."""
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Plot data
        ax.plot(ext_um, force_pN, 'bo', markersize=6, label='Data')
        
        # Plot fit
        # ext_smooth = np.linspace(min(ext_um), max(ext_um), 200)
        ext_smooth = np.linspace(min(ext_um), Lc_um-0.005, 200)
        force_fit = WormLikeChain.force_extension(ext_smooth, Lp_um, Lc_um)
        ax.plot(ext_smooth, force_fit, 'r-', linewidth=2, label=f'WLC fit (Lp={Lp_um*1000:.1f} nm)')
        
        ax.set_xlabel('Extension (μm)', fontsize=12)
        ax.set_ylabel('Force (pN)', fontsize=12)
        ax.set_title(title, fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

class MagneticTweezersAnalyzer:
    
    def __init__(self, bead_radius_um: float = Constants.BEAD_RADIUS_UM,
                 acquisition_freq: float = 60):
        
        self.calibrator = ForceCalibration(bead_radius_um)
        self.fs = acquisition_freq
        
    def detect_plateaus(self, magnet_z: np.ndarray, 
                        smooth_window: int = 200,
                        threshold: float = 1e-4) -> List[Plateau]:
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
                        duration=(i-start)/self.fs
                    ))
                start = None
        
        # Check if ending in plateau
        if start is not None and len(magnet_z) - start > 100:
            plateaus.append(Plateau(
                first_idx=start,
                last_idx=len(magnet_z)-1,
                magnet_height=np.mean(z_smooth[start:]),
                duration=(len(magnet_z)-start)/self.fs
            ))
        
        return plateaus
    
    def analyze_plateau(self, bead_data: BeadData, plateau: Plateau,
                        use_dimension: str = 'y') -> Dict:
        """
        Analyze a single plateau (constant magnet height).
        
        Parameters:
        -----------
        bead_data : BeadData
            Bead tracking data
        plateau : Plateau
            Plateau to analyze
        use_dimension : str
            Which dimension to use for fluctuations ('x' or 'y')
        
        Returns:
        --------
        Dictionary with analysis results
        """
        # Extract trace for this plateau
        trace = getattr(bead_data, use_dimension)[plateau.first_idx:plateau.last_idx+1]
        z_mean = np.mean(bead_data.z[plateau.first_idx:plateau.last_idx+1])
        
        # Calibrate force using all methods
        results = self.calibrator.calibrate_all_methods(trace, self.fs, z_mean, plot=False)
        
        return {
            'magnet_height_mm': plateau.magnet_height,
            'extension_um': z_mean,
            'duration_s': plateau.duration,
            'force_results': results
        }
    
    def analyze_experiment(self, bead_data: BeadData, 
                          use_dimension: str = 'x',
                          verbose: bool = True) -> pd.DataFrame:
        """
        Analyze complete experiment with multiple magnet heights.
        
        Parameters:
        -----------
        bead_data : BeadData
            Bead tracking data with magnet_z
        use_dimension : str
            'x' or 'y' for fluctuation analysis
        verbose : bool
            Print progress
        
        Returns:
        --------
        DataFrame with results for each plateau
        """
        # Call detect_plateau
        plateaus = self.detect_plateaus(bead_data.magnet_z)
        
        if verbose:
            print(f"Found {len(plateaus)} plateaus")
        
        # Call analyze_plateau
        results_list = []
        
        for i, plateau in enumerate(plateaus):
            if verbose:
                print(f"\nAnalyzing plateau {i+1}/{len(plateaus)} (height={plateau.magnet_height:.3f} mm)")
            
            try:
                result = self.analyze_plateau(bead_data, plateau, use_dimension)
                
                # Extract forces from each method
                row = {
                    'plateau_idx': i,
                    'magnet_height_mm': result['magnet_height_mm'],
                    'extension_um': result['extension_um'],
                    'duration_s': result['duration_s'],
                }
                
                for method, res in result['force_results'].items():
                    if isinstance(res, CalibrationResult):
                        row[f'force_{method}_pN'] = res.force_pN
                        row[f'kappa_{method}_pN_um'] = res.kappa_pN_um
                        row[f'fc_{method}_Hz'] = res.corner_freq_Hz
                    else:
                        row[f'force_{method}_pN'] = res
                
                results_list.append(row)
                
            except Exception as e:
                print(f"  Failed: {e}")
        
        return pd.DataFrame(results_list)
    
    def fit_force_vs_magnet_distance(self, df: pd.DataFrame, method: str = 'PSD',
                                      plot: bool = True) -> Dict:
        """
        Fit force vs magnet distance to double exponential.
        
        df : DataFrame
            Results from analyze_experiment
        method : str
            Which force method to use ('PSD', 'Allan', 'te_Velthuis')
        """
        force_col = f'force_{method}_pN'
        if force_col not in df.columns:
            raise ValueError(f"Method {method} not found in results")
        
        heights = df.loc[:, 'magnet_height_mm'].values
        forces = df.loc[:, force_col].values
        
        # Sort by height
        sort_idx = np.argsort(heights)
        heights = heights[sort_idx]
        forces = forces[sort_idx]
        
        # Double exponential fit: F = F0 + A1*exp(-h/λ1) + A2*exp(-h/λ2)
        def double_exp(h, F0, A1, lam1, A2, lam2):
            return F0 + A1 * np.exp(-h/lam1) + A2 * np.exp(-h/lam2)
            # return F0 *(A1 * np.exp(-h/lam1) + A2 * np.exp(-h/lam2))
        
        # Initial guesses
        p0 = [min(forces), max(forces)-min(forces), 0.5, 
              (max(forces)-min(forces))/2, 0.5]
        
        try:
            popt, pcov = optimize.curve_fit(double_exp, heights, forces, p0=p0,
                                            bounds=([0, 0, 0.1, 0, 0.1], 
                                                    [np.inf, np.inf, 5, np.inf, 5]))
            
            # Calculate R-squared
            residuals = forces - double_exp(heights, *popt)
            ss_res = np.sum(residuals**2)
            ss_tot = np.sum((forces - np.mean(forces))**2)
            r_squared = 1 - (ss_res / ss_tot)
            
            if plot:
                h_smooth = np.linspace(min(heights), max(heights), 100)
                f_smooth = double_exp(h_smooth, *popt)
                
                fig, ax = plt.subplots(figsize=(8, 6))
                '''
                ax.semilogy(heights, forces, 'bo', markersize=8, label='Data')
                ax.semilogy(h_smooth, f_smooth, 'r-', linewidth=2, label='Double exp fit')
                '''
                # Plot data points (regular scale)
                ax.plot(heights, forces, 'bo', markersize=8, 
                        label='Experimental data', alpha=0.7)
                
                # Plot fit (regular scale)
                ax.plot(h_smooth, f_smooth, 'r-', linewidth=2, 
                        label=f'Double exponential fit (R²={r_squared:.3f})')
                
                ax.set_xlabel('Magnet Height (mm)', fontsize=12)
                ax.set_ylabel('Force (pN)', fontsize=12)
                ax.set_title(f'Force vs Magnet Height ({method} method)', fontsize=14)
                ax.legend()
                ax.grid(True, alpha=0.3)
                
                # Add text box with fit parameters
                textstr = f'F0 = {popt[0]:.2f} pN\n'
                textstr += f'A1 = {popt[1]:.2f} pN, λ₁ = {popt[2]:.3f} mm\n'
                textstr += f'A2 = {popt[3]:.2f} pN, λ₂ = {popt[4]:.3f} mm'
                    
                props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
                ax.text(0.6, 0.95, textstr, transform=ax.transAxes, fontsize=10,
                           verticalalignment='top', bbox=props)
                
                # plt.tight_layout()
                plt.show()
            
            return {
                'F0_pN': popt[0],
                'A1_pN': popt[1],
                'lambda1_mm': popt[2],
                'A2_pN': popt[3],
                'lambda2_mm': popt[4],
                'parameters': popt
            }
        except Exception as e:
            print(f"Double exponential fit failed: {e}")
            return None

def load_bead_data(file: str, motor_file: str = None) -> BeadData:
    """
    Load bead tracking data from text files.
    
    Expected format for trace_file: columns [t, x, y, z, x_ref, y_ref, z_ref] (μm)
    Expected format for motor_file: magnet z-position (mm)
    
    Parameters:
    -----------
    trace_file : str
        Path to bead trace file
    motor_file : str
        Path to magnet motor file (optional)
    
    Returns:
    --------
    BeadData object
    """
    # Load trace data
    data = np.loadtxt(file)
    
    z_ref = data[:, 4]
    # z_ref = data[:, 7]   # For test 14 only
    from scipy.ndimage import uniform_filter1d
    Nsmooth = 100

    # Option A: Using uniform_filter1d (recommended, fast)
    z_smooth = uniform_filter1d(z_ref, size=Nsmooth, mode='nearest')

    z_offset = np.min(z_smooth)
    
    if data.ndim == 1:
        # Single column - assume it's y
        y = data
        x = np.zeros_like(y)
        z = np.zeros_like(y)
    else:
        # Three or more columns - assume [x, y, z]
        # x_raw = data[:, 2]   # For test 14 only
        # x_ref = data[:, 5]   # For test 14 only
        x_raw = data[:, 5]
        x_ref = data[:, 2]
        x = (x_raw - np.mean(x_raw))-(x_ref - np.mean(x_ref))
        y_raw = data[:, 6]
        y_ref = data[:, 3]
        # y_raw = data[:, 3]   # For test 14 only
        # y_ref = data[:, 6]   # For test 14 only
        # y = y_raw
        y = (y_raw - np.mean(y_raw))-(y_ref - np.mean(y_ref))
        z_raw = data[:, 7]
        # z_raw = data[:, 4]   # For test 14 only
        z = z_raw - z_offset
        # Correction for negative z
        z_raw_min = np.min(z_raw)   
        if z_raw_min < z_offset:
            z_min = np.min(z)
            z = z -z_min
    
    # Load motor data if provided
    if motor_file:
        magnet_z = np.loadtxt(motor_file)
        if magnet_z.ndim > 1:
            magnet_z = magnet_z[:, 2]  # Take first column if multi-column
    else:
        magnet_z = None
    
    # Create time array
    time = np.arange(len(z)) / 110  # Assuming 110 Hz, adjust as needed
    
    return BeadData(time=time, x=x, y=y, z=z, magnet_z=magnet_z)

def bead_data_extention(file: str, motor_file: str = None):
    # Load trace data
    data = np.loadtxt(file)
    
    # z_ref = data[:, 7]
    z_ref = data[:, 4]
    from scipy.ndimage import uniform_filter1d
    Nsmooth = 100

    # Option A: Using uniform_filter1d (recommended, fast)
    z_smooth = uniform_filter1d(z_ref, size=Nsmooth, mode='nearest')

    z_offset = np.min(z_smooth)
    
    if data.ndim == 1:
        # Single column - assume it's y
        y = data
        x = np.zeros_like(y)
        z = np.zeros_like(y)
    else:
        # z_raw = data[:, 4]
        z_raw = data[:, 7]
        z = z_raw - z_offset
    min_ext = np.min(z)
    max_ext = np.max(z)
    return min_ext, max_ext

def analyze_real_data(trace_file: str, motor_file: str = None,
                      bead_radius_um: float = 1.4,
                      acquisition_freq: float = 110,
                      use_dimension: str = 'y') -> pd.DataFrame:

    print(f"Loading data from {trace_file}...")
    bead_data = load_bead_data(trace_file, motor_file)
    
    print(f"Data shape: {len(bead_data.time)} points")
    print(f"Acquisition frequency: {acquisition_freq} Hz")
    
    # Create analyzer
    analyzer = MagneticTweezersAnalyzer(
        bead_radius_um=bead_radius_um,
        acquisition_freq=acquisition_freq
    )
    
    # Analyze experiment
    df_results = analyzer.analyze_experiment(bead_data, use_dimension=use_dimension)
    
    # Fit force vs magnet distance
    print("\nFitting force vs magnet distance...")
    for method in ['te_Velthuis', 'PSD', 'Allan']:
        if f'force_{method}_pN' in df_results.columns:
            fit = analyzer.fit_force_vs_magnet_distance(df_results, method=method, plot=True)
            if fit:
                print(f"\n{method} method fit:")
                print(f"  F0 = {fit['F0_pN']:.2f} pN")
                print(f"  A1 = {fit['A1_pN']:.2f} pN")
                print(f"  A2 = {fit['A2_pN']:.2f} pN")
                print(f"  λ1 = {fit['lambda1_mm']:.3f} mm")
                print(f"  λ2 = {fit['lambda2_mm']:.3f} mm")
    
    return df_results

def usage():
    
    # ------------------------------------------------------------------------
    # Example 1: Synthetic data (simulate a bead trace)
    # ------------------------------------------------------------------------
    print("\n1. Generating synthetic bead trace...")
    
    # Parameters
    fs = 100  # Hz
    duration = 10  # seconds
    true_force = 2.0  # pN
    z_mean = 2.0  # μm
    
    # Generate synthetic trace
    t = np.arange(0, duration, 1/fs)
    n = len(t)
    
    # Estimate expected variance from force: σ² = kT·z/F
    expected_sigma = np.sqrt(Constants.kT_um * z_mean / true_force)
    
    # Generate colored noise (approximate Brownian motion)
    np.random.seed(42)
    white_noise = np.random.randn(n)
    # Simple low-pass filter to approximate corner frequency
    fc_true = true_force / (6 * np.pi * Constants.VISCOSITY * Constants.BEAD_RADIUS_UM * z_mean)
    b, a = signal.butter(2, fc_true/(fs/2), btype='low')
    colored_noise = signal.filtfilt(b, a, white_noise)
    colored_noise = colored_noise / np.std(colored_noise) * expected_sigma
    
    trace = colored_noise
    
    # ------------------------------------------------------------------------
    # Example 2: Calibrate force using all three methods
    # ------------------------------------------------------------------------
    print("\n2. Calibrating force...")
    
    calibrator = ForceCalibration(bead_radius_um=1.4)
    
    results = calibrator.calibrate_all_methods(trace, fs, z_mean, plot=True)
    
    print("\n   Results:")
    print(f"   Variance estimate:  {results['variance_estimate']:.3f} pN (target: {true_force} pN)")
    
    # for method in ['PSD', 'Allan', 'te_Velthuis']:
    for method in ['PSD', 'Allan']:
        if results[method] is not None:
            r = results[method]
            print(f"   {method:12s}: {r.force_pN:.3f} pN, fc={r.corner_freq_Hz:.1f} Hz")
    
    # ------------------------------------------------------------------------
    # Example 3: WLC fitting
    # ------------------------------------------------------------------------
    print("\n3. Worm-like chain fitting example...")
    
    # Generate synthetic WLC data
    Lp_true = 0.045  # μm (45 nm)
    Lc_true = 0.714   # μm (2.1 kbp)
    
    extensions = np.linspace(0.5, 6.5, 60)
    forces_true = WormLikeChain.force_extension(extensions, Lp_true, Lc_true)
    # Add noise
    forces_measured = forces_true + np.random.randn(len(forces_true)) * 0.1
    
    # Fit WLC
    Lp_fit, Lc_fit = WormLikeChain.fit_wlc(extensions, forces_measured)
    
    print(f"   True:  Lp = {Lp_true*1000:.1f} nm, Lc = {Lc_true:.2f} μm")
    print(f"   Fitted: Lp = {Lp_fit*1000:.1f} nm, Lc = {Lc_fit:.2f} μm")
    
    WormLikeChain.plot_fit(extensions, forces_measured, Lp_fit, Lc_fit, 
                           title="WLC Fit Example")
    
    return results

if __name__ == "__main__":
    # analyze_real_data("/Users/wutianyue/Downloads/MT data/240207_test_19.txt", "/Users/wutianyue/Downloads/MT data/240207_test_19_motors.txt")
    # usage()
    
    Lp_true = 0.050  # μm (50nm)
    Lc_true = 0.680   # μm (2kbp)
    
    # df_results = analyze_real_data("/Users/wutianyue/Downloads/240207_test_19.txt", "/Users/wutianyue/Downloads/240207_test_19_motors.txt")
    df_results = analyze_real_data("/Users/wutianyue/Downloads/MT data/260430_test3_zlut_2.txt", "/Users/wutianyue/Downloads/MT data/260430_test3_zlut_2_motors.txt")
    
    '''
    forces_measured = df_results.loc[:, 'force_PSD_pN']
    extension_measured = df_results.loc[:, 'extension_um']
    extension_measured = extension_measured + 0.15
    print(forces_measured)
    print(extension_measured)
    Lp_fit, Lc_fit = WormLikeChain.fit_wlc(extension_measured, forces_measured, Lp_true, Lc_true)
    
    print(f"   True:  Lp = {Lp_true*1000:.1f} nm, Lc = {Lc_true:.2f} μm")
    print(f"   Fitted: Lp = {Lp_fit*1000:.1f} nm, Lc = {Lc_fit:.2f} μm")
    
    WormLikeChain.plot_fit(extension_measured, forces_measured, Lp_fit, Lc_fit, title="WLC Fit (Test3_zlut_2)")
    '''
    # minz, maxz = bead_data_extention("/Users/wutianyue/Downloads/MT data/240207_test_14.txt")
    # print(minz, maxz)
    '''
    extensions = np.linspace(minz, maxz, 60)
    force_wlc = WormLikeChain.force_extension(extensions, Lp_true, Lc_true)
    print(force_wlc)
    
    # standard DNA WLC plot
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ext_smooth = np.linspace(0, 0.679, 200)
    force_fit = WormLikeChain.force_extension(ext_smooth, Lp_true, Lc_true)
    ax.plot(ext_smooth, force_fit, 'r-', linewidth=2, label='WLC fit (Lp=45 nm, Lc=680 nm)')
    
    ax.set_xlabel('Extension (μm)', fontsize=12)
    ax.set_ylabel('Force (pN)', fontsize=12)
    ax.set_title('Standard Worm-Like Chain DNA', fontsize=14)
    ax.legend()
    plt.show()
    '''