import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import pickle
from astropy.io import fits
from scipy.stats import norm, chi2
from scipy.optimize import curve_fit
from collections import Counter
from typing import Dict, Any
import os

# Global Plotting Configuration
figsize_2column_wide = (7.1, 5)
figsize_2column_long = (7.1, 9)
figsize_1column = (3.35, 5)
C_KMS = 299792.458  # Speed of light in km/s

class LineList:
    def __init__(self, ion_name, wavelength, measure_flux, wave_min=None, wave_max=None):
        self.ion_name = np.asarray(ion_name)
        self.wavelength = np.asarray(wavelength)
        self.measure_flux = np.asarray(measure_flux)

        self.wave_min = np.asarray(wave_min) if wave_min is not None else self.wavelength.copy()
        self.wave_max = np.asarray(wave_max) if wave_max is not None else self.wavelength.copy()

    @classmethod
    def from_csv(cls, filepath, detector_wave_min, detector_wave_max):
        df = pd.read_csv(filepath)
        raw_waves, raw_ions, raw_measure = df['Wavelength'].values, df['Ion'].values, df['Measure_flux'].values
        mask = (raw_waves >= detector_wave_min) & (raw_waves <= detector_wave_max)
        return cls(ion_name=raw_ions[mask], wavelength=raw_waves[mask], measure_flux=raw_measure[mask])


class Spectrum:
    def __init__(self, wavelength, flux, uncertainty, target_name="Unknown"):
        self.target_name = target_name
        sort_idx = np.argsort(wavelength)
        self.wavelength = wavelength[sort_idx]
        self.flux = flux[sort_idx]
        self.uncertainty = uncertainty[sort_idx]
        
        self.bg_valid = None
        self.linelist = None
        self.grouped_lines = None
        self.int_wave_min, self.int_wave_max = None, None
        self.poly_coeff = None
        self.bg_fit_type = 'poly' 
        self.int_flux, self.int_unc = None, None
        
        self.mc_bg_valid_masks = []
        self.mc_fit_types = []

    @classmethod
    def from_fits(cls, filepath):
        with fits.open(filepath) as hdul:
            target_name = hdul[0].header.get('TARGNAME', 'Unknown')
            w = np.array(hdul[1].data['WAVELENGTH']).flatten()
            f = np.array(hdul[1].data['FLUX']).flatten()
            e = np.array(hdul[1].data['ERROR']).flatten()
            
        valid_mask = (w > 0) & (e > 0)
        return cls(w[valid_mask], f[valid_mask], e[valid_mask], target_name=target_name)

    def save(self, filepath):
        with open(filepath, 'wb') as f: pickle.dump(self, f)
            
    @classmethod
    def load(cls, filepath):
        with open(filepath, 'rb') as f: return pickle.load(f)
        
    def load_linelist(self, filepath):
        self.linelist = LineList.from_csv(filepath, np.min(self.wavelength), np.max(self.wavelength))

    def group_lines(self, delta_v=300.0):
        if not self.linelist or len(self.linelist.wavelength) == 0: return

        sorted_idx = np.argsort(self.linelist.wavelength)
        waves = self.linelist.wavelength[sorted_idx]
        ions = self.linelist.ion_name[sorted_idx]
        measures = self.linelist.measure_flux[sorted_idx]
        
        w_mins = waves - (waves * delta_v / C_KMS)
        w_maxs = waves + (waves * delta_v / C_KMS)

        names, grp_waves, grp_mins, grp_maxs, grp_measures = [], [], [], [], []
        cur_waves, cur_ions, cur_measures, cur_wmax = [waves[0]], [ions[0]], [measures[0]], w_maxs[0]

        for i in range(1, len(waves)):
            if w_mins[i] <= cur_wmax:
                cur_waves.append(waves[i])
                cur_ions.append(ions[i])
                cur_measures.append(measures[i])
                cur_wmax = max(cur_wmax, w_maxs[i])
            else:
                names.append("+".join(dict.fromkeys(cur_ions)) + "_blend" if len(cur_waves) > 1 else cur_ions[0])
                grp_waves.append(np.mean(cur_waves))
                grp_mins.append(np.min(cur_waves))
                grp_maxs.append(np.max(cur_waves))
                grp_measures.append(1 if any(m == 1 for m in cur_measures) else 0)

                cur_waves, cur_ions, cur_measures, cur_wmax = [waves[i]], [ions[i]], [measures[i]], w_maxs[i]
                
        names.append("+".join(dict.fromkeys(cur_ions)) + "_blend" if len(cur_waves) > 1 else cur_ions[0])
        grp_waves.append(np.mean(cur_waves))
        grp_mins.append(np.min(cur_waves))
        grp_maxs.append(np.max(cur_waves))
        grp_measures.append(1 if any(m == 1 for m in cur_measures) else 0)
        
        self.grouped_lines = LineList(names, grp_waves, grp_measures, wave_min=grp_mins, wave_max=grp_maxs)
        
    def eval_bg(self, w, coeff=None, fit_type=None):
        if coeff is None: coeff = self.poly_coeff
        if fit_type is None: fit_type = self.bg_fit_type
        if fit_type == 'log':
            a, b, c, anchor = coeff
            dx = np.clip(np.abs(w - anchor), 1e-3, None)
            return a * (dx ** b) + c
        return np.polyval(coeff, w)

    def background_fit(self, l_min, l_max, bg_params=None, flux_array=None, line_center=None, global_forbidden_regions=None, verbose=True):
        y_flux = self.flux if flux_array is None else flux_array
        if bg_params is None:
            bg_params = {'poly_deg': 'auto_log', 'bg_offset_v': 300.0, 'bg_width_v': 200.0,
                         'exclusion_v': 150.0, 'clip_sigma': 3.0, 'max_iters': 7}
            
        poly_deg = bg_params.get('poly_deg', 'auto_log')
        clip_sigma = bg_params.get('clip_sigma', 3.0)
        max_iters = bg_params.get('max_iters', 7)
        max_auto_deg = bg_params.get('max_auto_deg', 3)
        bg_offset_v = bg_params.get('bg_offset_v', 300.0)
        bg_width_v = bg_params.get('bg_width_v', 200.0)
        exclusion_v = bg_params.get('exclusion_v', 150.0)
        
       # Ensure we have a valid center to reference, fallback to midpoint if missing
        center = line_center if line_center is not None else (l_min + l_max) / 2.0

        L_right = center - (center * bg_offset_v / C_KMS)
        L_left  = L_right - (center * bg_width_v / C_KMS)
        R_left  = center + (center * bg_offset_v / C_KMS)
        R_right = R_left + (center * bg_width_v / C_KMS)

        initial_valid = ((self.wavelength >= L_left) & (self.wavelength <= L_right)) | \
                        ((self.wavelength >= R_left) & (self.wavelength <= R_right))
        
        # EXCLUDE PASS 1 LINES FROM BACKGROUND FIT
        if global_forbidden_regions is not None:
            for f_min, f_max in global_forbidden_regions:
                in_forbidden = (self.wavelength >= f_min) & (self.wavelength <= f_max)
                initial_valid &= ~in_forbidden
                
        if self.linelist is not None and len(self.linelist.wavelength) > 0:
            for w0 in self.linelist.wavelength:
                w_excl_min = w0 - (w0 * exclusion_v / C_KMS)
                w_excl_max = w0 + (w0 * exclusion_v / C_KMS)
                in_exclusion_zone = (self.wavelength >= w_excl_min) & (self.wavelength <= w_excl_max)
                initial_valid &= ~in_exclusion_zone
                
        if not np.any(initial_valid):
            raise ValueError("Background regions contain no data points. Region is too crowded.")

        def fit_degree(degree, valid_mask):
            valid = valid_mask.copy()
            for _ in range(max_iters):
                coeff = np.polyfit(self.wavelength[valid], y_flux[valid], degree, w=1.0/self.uncertainty[valid])
                res = y_flux[valid] - np.polyval(coeff, self.wavelength[valid])
                std_res = np.std(res)
                if std_res == 0: break 
                outliers = np.abs(res) > (clip_sigma * std_res)
                if not np.any(outliers): break 
                new_valid = valid.copy()
                new_valid[np.where(valid)[0][outliers]] = False
                if np.sum(new_valid) <= degree + 2: break
                valid = new_valid
            coeff, cov = np.polyfit(self.wavelength[valid], y_flux[valid], degree, w=1.0/self.uncertainty[valid], cov=True)
            return coeff, cov, valid
            
        def fit_log(valid_mask):
            valid = valid_mask.copy()
            if np.sum(valid) < 5: return None, None, valid
            def log_model(x, a, b, c, anc):
                dx = np.clip(np.abs(x - anc), 1e-3, None)
                return a * (dx ** b) + c
            coeff = None
            for _ in range(max_iters):
                try:
                    flux_valid = y_flux[valid]
                    if coeff is None:
                        b_guess = -2.0 
                        anchor_guess = 1215.67 
                        dx_mean = np.mean(np.abs(self.wavelength[valid] - anchor_guess))
                        flux_mean = np.mean(flux_valid)
                        c_guess = np.min(flux_valid)
                        a_guess = (flux_mean - c_guess) / (dx_mean ** b_guess)
                        p0 = [a_guess, b_guess, c_guess, anchor_guess]
                    else:
                        p0 = coeff
                    opt_coeff, opt_cov = curve_fit(log_model, self.wavelength[valid], flux_valid, 
                                                   p0=p0, sigma=self.uncertainty[valid], absolute_sigma=True, maxfev=10000)
                    coeff, cov = opt_coeff, opt_cov
                except (RuntimeError, np.linalg.LinAlgError):
                    return None, None, valid
                fit_flux = log_model(self.wavelength[valid], *coeff)
                res = y_flux[valid] - fit_flux
                std_res = np.std(res)
                if std_res == 0: break
                outliers = np.abs(res) > (clip_sigma * std_res)
                if not np.any(outliers): break 
                new_valid = valid.copy()
                new_valid[np.where(valid)[0][outliers]] = False
                if np.sum(new_valid) <= 5: break
                valid = new_valid
            if coeff is None: return None, None, valid
            return coeff, cov, valid

        def calc_fit_metrics(coeff, valid_mask, is_log=False):
            n_points = np.sum(valid_mask)
            if is_log:
                fit_y = self.eval_bg(self.wavelength[valid_mask], coeff, fit_type='log')
                k_params = 4
            else:
                fit_y = np.polyval(coeff, self.wavelength[valid_mask])
                k_params = len(coeff)
            chi2_val = np.sum(((y_flux[valid_mask] - fit_y) / self.uncertainty[valid_mask])**2)
            bic = chi2_val + k_params * np.log(n_points)
            return chi2_val, bic, n_points, k_params

        mode = str(poly_deg).lower()
        if mode == 'log':
            best_coeff, best_cov, best_valid = fit_log(initial_valid)
            if best_coeff is None: raise ValueError("Log/Power curve_fit failed to converge.")
            best_type = 'log'
        elif mode == 'auto_log':
            candidates = []
            for deg in [0, 1, 2]:
                if np.sum(initial_valid) > deg + 2:
                    c, cv, v = fit_degree(deg, initial_valid)
                    if cv is not None and np.isfinite(cv[0, 0]):
                        _, bic_val, _, _ = calc_fit_metrics(c, v, is_log=False)
                        candidates.append((bic_val, c, cv, v, f'poly_{deg}'))
            c_log, cv_log, v_log = fit_log(initial_valid)
            if c_log is not None:
                _, bic_log, _, _ = calc_fit_metrics(c_log, v_log, is_log=True)
                candidates.append((bic_log, c_log, cv_log, v_log, 'log'))
            if not candidates: raise ValueError("All auto_log background candidate fits failed.")
            candidates.sort(key=lambda x: x[0])
            _, best_coeff, best_cov, best_valid, best_type = candidates[0]
        elif mode in ['auto', 'auto_poly']:
            best_coeff, best_cov, best_valid = fit_degree(1, initial_valid)
            best_type = 'poly_1'
            for test_deg in range(2, max_auto_deg + 1):
                if np.sum(initial_valid) <= test_deg + 2: break
                coeff, cov, valid = fit_degree(test_deg, initial_valid)
                if cov is None or not np.isfinite(cov[0, 0]) or cov[0, 0] <= 0: break
                curvature_snr = np.abs(coeff[0] / np.sqrt(cov[0, 0]))
                if curvature_snr > 5.0:
                    best_coeff, best_cov, best_valid = coeff, cov, valid
                    best_type = f'poly_{test_deg}'
                else: break
        else:
            deg = int(poly_deg)
            best_coeff, best_cov, best_valid = fit_degree(deg, initial_valid)
            best_type = f'poly_{deg}'

        return best_coeff, best_cov, best_valid, best_type

    def calculate_window_p_value(self, windows, S_bg):
        window_flux, window_baseline, window_unc = windows
        window_residuals = window_flux - window_baseline 
        raw_chisq = np.sum(window_residuals**2)
        adj_chisq = raw_chisq / (S_bg**2)
        dof = len(window_residuals)
        if dof == 0: return 0.0, np.array([])
        p_value = chi2.sf(adj_chisq, df=dof)
        return float(p_value), window_residuals

    def integrate_region(self, wave_min, wave_max, poly_coeff, flux_array=None, fit_type=None):
        if flux_array is None: flux_array = self.flux
        mask = (self.wavelength >= wave_min) & (self.wavelength <= wave_max)
        if not np.any(mask): return 0.0 
        w, f = self.wavelength[mask], flux_array[mask]
        bg = self.eval_bg(w, poly_coeff, fit_type=fit_type)
        net_flux = f - bg
        weights = np.gradient(w)
        return float(np.sum(net_flux * weights))

    def auto_integrate_line(self, line_center, window_size=5, step_size=5, req_consec=1, 
                            p_threshold=0.05, mc_samples=100, total_window_width=3.0, 
                            bg_method=None, bg_params=None, max_moment_n=3,
                            left_stop_wave=None, right_stop_wave=None, global_forbidden_regions=None, plot=False):
        
        window_size = int(window_size)
        step_size = int(step_size)
        req_consec = int(req_consec)
        
        if bg_params is None:
            bg_params = {'bg_offset_v': 300.0, 'bg_width_v': 200.0, 
                         'exclusion_v': 150.0, 'clip_sigma': 3.0, 'max_iters': 7}
        if bg_method is not None:
            bg_params['poly_deg'] = bg_method
        else:
            bg_params['poly_deg'] = 1  
            
        measure_it = 1
        all_lines = []
        l_min, l_max = line_center, line_center
        
        if self.grouped_lines:
            all_lines = self.grouped_lines.wavelength
            for i, w in enumerate(self.grouped_lines.wavelength):
                if (self.grouped_lines.wave_min[i] - 0.1) <= line_center <= (self.grouped_lines.wave_max[i] + 0.1):
                    l_min, l_max = self.grouped_lines.wave_min[i], self.grouped_lines.wave_max[i]
                    measure_it = self.grouped_lines.measure_flux[i]
                    break
        elif self.linelist:
            all_lines = self.linelist.wavelength
            
        # --- 1. Line Boundary Masking ---
        # Extract exclusion_v from bg_params
        exclusion_v = bg_params.get('exclusion_v', 150.0)

        # --- 1. Line Boundary Masking ---
        if left_stop_wave is None:
            left_stop_wave = -np.inf
            for lw in all_lines:
                if lw < line_center - 1e-2:
                    # Stop at the upper edge (red side) of the left neighbor's exclusion zone
                    excl_edge = lw + (lw * exclusion_v / C_KMS)
                    left_stop_wave = max(left_stop_wave, excl_edge)
                    
        if right_stop_wave is None:
            right_stop_wave = np.inf
            for lw in all_lines:
                if lw > line_center + 1e-2:
                    # Stop at the lower edge (blue side) of the right neighbor's exclusion zone
                    excl_edge = lw - (lw * exclusion_v / C_KMS)
                    right_stop_wave = min(right_stop_wave, excl_edge)
                
        left_stop_idx = int(np.argmin(np.abs(self.wavelength - left_stop_wave))) if left_stop_wave != -np.inf else 0
        right_stop_idx = int(np.argmin(np.abs(self.wavelength - right_stop_wave))) if right_stop_wave != np.inf else len(self.wavelength)-1

        def run_crawler(target_flux, target_coeff, curr_bg_type, curr_bg_valid, start_idx_L, start_idx_R):
            bg_baseline = self.eval_bg(self.wavelength[curr_bg_valid], target_coeff, fit_type=curr_bg_type)
            bg_residuals = target_flux[curr_bg_valid] - bg_baseline
            
            valid_residuals_right = bg_residuals[self.wavelength[curr_bg_valid] > self.wavelength[start_idx_R]]
            if len(valid_residuals_right) > 0:
                _, S_bg = norm.fit(valid_residuals_right)
            else:
                S_bg = np.nanstd(bg_residuals)

            def _expand_boundary(idx, direction):
                count, curr_idx = 0, idx
                while count < req_consec:
                    # STRICT HALT: Hit boundary from Pass 1 limits
                    if (direction == -1 and curr_idx - window_size <= left_stop_idx) or \
                       (direction == 1 and curr_idx + window_size >= right_stop_idx):
                        break
                        
                    if direction == 1:
                        start_idx = curr_idx
                        end_idx = curr_idx + window_size
                        next_idx = curr_idx + step_size
                    else:
                        start_idx = curr_idx - window_size
                        end_idx = curr_idx
                        next_idx = curr_idx - step_size

                    window_f = target_flux[start_idx:end_idx]
                    window_e = self.uncertainty[start_idx:end_idx]
                    window_w = self.wavelength[start_idx:end_idx]
                    window_base = self.eval_bg(window_w, target_coeff, fit_type=curr_bg_type)

                    p_value, _ = self.calculate_window_p_value(
                        windows=(window_f, window_base, window_e), S_bg=S_bg
                    )
                            
                    count = count + 1 if p_value >= p_threshold else 0
                    curr_idx = next_idx
                return curr_idx

            final_L = _expand_boundary(start_idx_L, direction=-1)
            final_R = _expand_boundary(start_idx_R, direction=1)
            return min(final_L, final_R), max(final_L, final_R)

        # --- 2. Fit Background and Run Initial Crawler ---
        try:
            poly_coeff_main, _, bg_valid_main, bg_fit_type = self.background_fit(
                l_min, l_max, bg_params=bg_params, line_center=line_center, 
                global_forbidden_regions=global_forbidden_regions, verbose=False
            )
        except ValueError:
            print(f"Warning: Background fit failed for line at {line_center}.")
            return None
            
        idx_L_start = int(np.argmin(np.abs(self.wavelength - l_min)))
        idx_R_start = int(np.argmin(np.abs(self.wavelength - l_max)))
        
        nom_min_idx, nom_max_idx = run_crawler(self.flux, poly_coeff_main, bg_fit_type, bg_valid_main, idx_L_start, idx_R_start)
        
        self.poly_coeff = poly_coeff_main
        self.bg_fit_type = bg_fit_type
        self.bg_valid = bg_valid_main
        exclusion_l_min = self.wavelength[nom_min_idx]
        exclusion_l_max = self.wavelength[nom_max_idx]

        # --- 3. Monte Carlo Loop ---
        rng = np.random.default_rng()
        region_mask = (self.wavelength >= line_center - total_window_width) & (self.wavelength <= line_center + total_window_width)
        flux_in_region = self.flux[region_mask]
        unc_in_region = self.uncertainty[region_mask]
        mc_region_fluxes = rng.normal(loc=flux_in_region, scale=unc_in_region, size=(mc_samples, len(flux_in_region)))
        
        self.mc_integrals, self.mc_bounds, self.bg_fit_coffs, self.mc_bg_valid_masks, self.mc_fit_types = [], [], [], [], []
        
        for i in range(mc_samples):
            current_flux = self.flux.copy()
            current_flux[region_mask] = mc_region_fluxes[i]
            
            try:
                curr_coeff, _, curr_valid, curr_type = self.background_fit(
                    exclusion_l_min, exclusion_l_max, bg_params=bg_params, flux_array=current_flux, 
                    line_center=line_center, global_forbidden_regions=global_forbidden_regions, verbose=False
                )
            except ValueError:
                continue
            
            # Start MC crawl from the core line bounds!
            mc_min_idx, mc_max_idx = run_crawler(current_flux, curr_coeff, curr_type, curr_valid, idx_L_start, idx_R_start)
            w_min_mc, w_max_mc = self.wavelength[mc_min_idx], self.wavelength[mc_max_idx]
            
            int_val = self.integrate_region(w_min_mc, w_max_mc, curr_coeff, flux_array=current_flux, fit_type=curr_type)
            
            self.mc_bounds.append((w_min_mc, w_max_mc))
            self.mc_integrals.append(int_val)
            self.bg_fit_coffs.append(curr_coeff)
            self.mc_bg_valid_masks.append(curr_valid)
            self.mc_fit_types.append(curr_type)

        if len(self.mc_integrals) == 0: return None

        # --- 4. Print MC Selected Models Summary ---
        type_counts = Counter(self.mc_fit_types)
        total_success = len(self.mc_fit_types)
        if total_success > 0:
            summary_strs = [f"{count/total_success*100:.1f}% {mtype}" for mtype, count in type_counts.most_common()]
            print(f"MC Background Models Selected: {', '.join(summary_strs)}")

        # --- 5. Output Stats & Moments ---
        mc_fluxes = np.array(self.mc_integrals)
        mc_lefts = np.array([b[0] for b in self.mc_bounds])
        mc_rights = np.array([b[1] for b in self.mc_bounds])
        
        mc_bg_centers = np.array([
            self.eval_bg(np.array([(mc_lefts[i] + mc_rights[i]) / 2.0]), self.bg_fit_coffs[i], fit_type=self.mc_fit_types[i])[0]
            for i in range(len(self.mc_bounds))
        ])

        def get_stats(arr):
            p16, p50, p84 = np.percentile(arr, [16, 50, 84])
            unc = (p84 - p16) / 2.0
            return p16, p50, p84, unc

        f_16, f_val, f_84, f_unc = get_stats(mc_fluxes)
        l_16, l_val, l_84, l_unc = get_stats(mc_lefts)
        r_16, r_val, r_84, r_unc = get_stats(mc_rights)
        bg_16, bg_val, bg_84, bg_unc = get_stats(mc_bg_centers)

        left_100_prob = np.max(mc_lefts)
        right_100_prob = np.min(mc_rights)

        self.int_flux, self.int_unc = f_val, f_unc
        self.int_wave_min, self.int_wave_max = l_val, r_val

        # Numerically calculate moments using exact median bounds
        nom_center = (l_val + r_val) / 2.0
        mask_m = (self.wavelength >= l_val) & (self.wavelength <= r_val)
        w_m, f_m = self.wavelength[mask_m], self.flux[mask_m]
        bg_m = self.eval_bg(w_m, self.poly_coeff, fit_type=self.bg_fit_type)
        net_m = f_m - bg_m

        results = {
            'flux_16th': f_16, 'flux_50th': f_val, 'flux_84th': f_84,
            'left_16th': l_16, 'left_50th': l_val, 'left_84th': l_84,
            'right_16th': r_16, 'right_50th': r_val, 'right_84th': r_84,
            'bg_16th': bg_16, 'bg_50th': bg_val, 'bg_84th': bg_84,
            'left_100_prob': left_100_prob,'right_100_prob': right_100_prob,
        }
        # sum_net = np.trapz(net_m, w_m) if len(w_m) > 1 else np.sum(net_m)
        
        if len(w_m) > 1:
            if max_moment_n is not None:
                for n in range(0, max_moment_n + 1):
                    results[f'moment_{n}'] = np.trapz(net_m * (w_m - nom_center)**n, w_m) #/ sum_net
        return results
    
    def calculate_significance(self, bg_params=None, global_forbidden_regions=None):
        """
        Calculates line SNR using the median height of the line compared to the 
        unclipped standard deviation of the exact background windows.
        """
        w_bg = self.wavelength[self.bg_valid]
        f_bg = self.flux[self.bg_valid]
        r_bg = f_bg - self.eval_bg(w_bg, self.poly_coeff, fit_type=self.bg_fit_type)

        # 1-sigma background residual height (or swap for np.nanstd(r_bg))
        bg_level = np.nanstd(r_bg)
        if bg_level == 0 or np.isnan(bg_level):
            bg_level = np.nanstd(r_bg)

        width_of_int = self.int_wave_max - self.int_wave_min
        snr_bg_scatter = self.int_flux / (bg_level * width_of_int)

        return {
            'snr_bg_scatter': float(snr_bg_scatter)
        }
    
    def plot_spectrum(self, wave_min=None, wave_max=None, ref_wave=None, savefig=False, ylim=None,global_forbidden_regions=None, **kwargs):
        if self.wavelength is None or self.flux is None: return

        wave_min = wave_min or (self.int_wave_min - 2.0 if self.int_wave_min else np.min(self.wavelength))
        wave_max = wave_max or (self.int_wave_max + 2.0 if self.int_wave_max else np.max(self.wavelength))
            
        mask = (self.wavelength >= wave_min) & (self.wavelength <= wave_max)
        if not np.any(mask): return
        
        has_mc = hasattr(self, 'mc_bounds') and len(self.mc_bounds) > 0
        panels = 2 if has_mc else 1
        
        if panels == 2:
            fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
            ax, ax_mc = axes[0], axes[1]
        else:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax_mc = None
            axes = [ax]
            
        ax.errorbar(self.wavelength[mask], self.flux[mask], yerr=self.uncertainty[mask], 
                    fmt='-', color='grey', alpha=0.6, ecolor='lightgrey', label='Spectrum', zorder=3, **kwargs)
        
        if self.poly_coeff is not None:
            w_bg = self.wavelength[mask]
            if hasattr(self, 'bg_fit_coffs') and len(self.bg_fit_coffs) > 0:
                if hasattr(self, 'mc_fit_types') and len(self.mc_fit_types) == len(self.bg_fit_coffs):
                    bg_evals = np.array([self.eval_bg(w_bg, c, fit_type=t) for c, t in zip(self.bg_fit_coffs, self.mc_fit_types)])
                else:
                    bg_evals = np.array([self.eval_bg(w_bg, c) for c in self.bg_fit_coffs])
                    
                bg_1sig_lower = np.percentile(bg_evals, 15.87, axis=0)
                bg_1sig_upper = np.percentile(bg_evals, 84.13, axis=0)
                
                ax.fill_between(w_bg, bg_1sig_lower, bg_1sig_upper, color='red', alpha=0.2, zorder=3, label=r'BG $1\sigma$ Spread')
                ax.plot(w_bg, self.eval_bg(w_bg, self.poly_coeff), color='red', ls='--', lw=1.5, label=f'Median Baseline ({self.bg_fit_type})', zorder=4)
            else:
                ax.plot(w_bg, self.eval_bg(w_bg, self.poly_coeff), color='red', ls='--', lw=1.5, label='Baseline', zorder=4)

        if has_mc and self.poly_coeff is not None:
            mc_alpha = 0.8 / len(self.mc_bounds)
            for i, (w_min_mc, w_max_mc) in enumerate(self.mc_bounds):
                mc_mask = (self.wavelength >= w_min_mc) & (self.wavelength <= w_max_mc)
                if np.any(mc_mask):
                    w_mc = self.wavelength[mc_mask]
                    f_mc = self.flux[mc_mask]
                    mc_c = self.bg_fit_coffs[i] if hasattr(self, 'bg_fit_coffs') and len(self.bg_fit_coffs) > i else self.poly_coeff
                    mc_t = self.mc_fit_types[i] if hasattr(self, 'mc_fit_types') and len(self.mc_fit_types) > i else self.bg_fit_type
                    bg_mc = self.eval_bg(w_mc, mc_c, fit_type=mc_t)
                    ax.fill_between(w_mc, bg_mc, f_mc, step='mid', color='orange', lw=0, alpha=mc_alpha, zorder=1)
            ax.plot([], [], color='orange', alpha=0.5, lw=5, label='MC Bounds Spread')

        if self.int_wave_min and self.int_wave_max and self.poly_coeff is not None:
            i_mask = (self.wavelength >= self.int_wave_min) & (self.wavelength <= self.int_wave_max)
            w_int, f_int = self.wavelength[i_mask], self.flux[i_mask]
            ax.errorbar(w_int, f_int, yerr=self.uncertainty[i_mask], fmt='-', color='green', alpha=0.6, label='Nominal Bound', zorder=2)

        

        if self.int_flux is not None and self.int_unc is not None:
            # 1. MC-based SNR
            snr_mc = self.int_flux / self.int_unc if self.int_unc > 0 else 0
            
            # 2. Fetch the background scatter significance
            sig_metrics = self.calculate_significance()
            snr_bg_text = f" | Data_SNR: {sig_metrics['snr_bg_scatter']:.1f}" if sig_metrics else ""

            # 3. Format the info box text
            info = (f"Flux: ({self.int_flux/1e-16:.2f} $\pm$ {self.int_unc/1e-16:.2f})e-16\n"
                    f"Flux_SNR: {snr_mc:.1f}{snr_bg_text}\n"
                    f"Bounds: [{self.int_wave_min:.2f}, {self.int_wave_max:.2f}]")
                    
            # if has_mc: info += f"\nMC Samples: {len(self.mc_bounds)}"
            
            ax.text(0.02, 0.95, info, transform=ax.transAxes, fontsize=11,
                    va='top', ha='left', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9), zorder=5)

        if hasattr(self, 'mc_bg_valid_masks') and len(self.mc_bg_valid_masks) > 0:
            bg_counts = np.sum(self.mc_bg_valid_masks, axis=0)
            bg_prob = bg_counts / len(self.mc_bg_valid_masks)
            plot_mask = bg_prob > 0
            w_bg, f_bg, p_bg = self.wavelength[plot_mask], self.flux[plot_mask], bg_prob[plot_mask]
            
            base_color = mcolors.to_rgba('tab:blue')
            rgba_colors = np.zeros((len(w_bg), 4))
            rgba_colors[:, 0], rgba_colors[:, 1], rgba_colors[:, 2] = base_color[0], base_color[1], base_color[2]
            rgba_colors[:, 3] = p_bg * 0.85
            ax.scatter(w_bg, f_bg, color=rgba_colors, marker='o', s=20, label='MC BG Fit Frequency', zorder=4)
        elif self.bg_valid is not None:
            ax.scatter(self.wavelength[self.bg_valid], self.flux[self.bg_valid], 
                       color='tab:blue', alpha=0.8, marker='o', s=20, label='Nominal BG Region', zorder=4)
            
        if ref_wave:
            secax = ax.secondary_xaxis('top', functions=(lambda x: (x - ref_wave)/ref_wave * C_KMS, lambda x: ref_wave * (1 + x/C_KMS)))
            secax.set_xlabel(f'Velocity (km/s) rel to {ref_wave} $\AA$')
            
        ax.set_ylabel("Flux")
        ax.set_xlim(wave_min, wave_max)
        ax.set_title(f"Spectrum Analysis ({self.target_name})")
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        if ylim is not None: 
            if ylim == 'auto': 
                # nsigma_ylim = 6
                int_mask = (self.wavelength >= self.int_wave_min) & (self.wavelength <= self.int_wave_max)
                # median_y = np.nanmedian(self.flux[mask])
                # std_y = np.nanstd(self.flux[mask])
                
                # print (f"Median flux: {median_y:.3e}, Std flux: {std_y:.3e}")
                lower_ylim = np.min(self.flux[int_mask]) - 1*np.nanstd(self.flux[int_mask]) #median_y - 3 * std_y
                upper_ylim = np.max(self.flux[int_mask]) + 4*np.nanstd(self.flux[int_mask]) #median_y + 10 * std_y
                # print (f"Auto Y-limits: {lower_ylim:.3e} to {upper_ylim:.3e}")
                ax.set_ylim(lower_ylim, upper_ylim)
            else:
                ax.set_ylim(ylim[0], ylim[1])
        
        if self.linelist is not None:
            if ylim == 'auto':
                y_max = upper_ylim
            elif ylim is not None:
                y_max = ylim[1]
            else:
                y_max = ylim[1] if ylim is not None else np.nanmax(self.flux[mask])
            for ion, w in zip(self.linelist.ion_name, self.linelist.wavelength):
                if wave_min <= w <= wave_max:
                    ax.axvline(x=w, color='red', ls=':', alpha=0.6, zorder=0)
                    ax.text(w, y_max, ion, rotation=90, va='top', ha='right', color='red', fontsize=9)

        if ax_mc is not None:
            w_mask = self.wavelength[mask]
            inclusion_counts = np.zeros_like(w_mask, dtype=float)
            for (w_min_mc, w_max_mc) in self.mc_bounds:
                in_bounds = (w_mask >= w_min_mc) & (w_mask <= w_max_mc)
                inclusion_counts[in_bounds] += 1
            inclusion_prob = inclusion_counts / len(self.mc_bounds)
            
            ax_mc.plot(w_mask,  inclusion_prob, color='orange', alpha=0.5, marker='x')
            ax_mc.axvline(self.int_wave_min, color='green', ls='--', lw=2, label='Median Bounds')
            ax_mc.axvline(self.int_wave_max, color='green', ls='--', lw=2)
            ax_mc.set_ylabel("Integration\nProbability")
            ax_mc.set_ylim(0, 1.1)
            ax_mc.legend(loc='upper right')
            ax_mc.grid(True, alpha=0.3)

        if global_forbidden_regions is not None:
            for f_min, f_max in global_forbidden_regions:
                if f_min < wave_max and f_max > wave_min:
                    ax.axvspan(max(f_min, wave_min), min(f_max, wave_max), color='grey', alpha=0.2, label='previous run')
                    if ax_mc is not None:
                        ax_mc.axvspan(max(f_min, wave_min), min(f_max, wave_max), color='grey', alpha=0.2)
        axes[-1].set_xlabel(r"Wavelength ($\AA$)")
        for a in axes[:-1]: a.tick_params(labelbottom=False)
        plt.tight_layout()
