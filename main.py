# from Spectrum import Spectrum
import matplotlib.pyplot as plt
import numpy as np
import glob
import os
from integrator import *

starnames = ['GJ551']#['GJ832', 'GJ849', 'GJ876', 'GJ1132', 'HD40307', 'HD85512', 'HD97658', 'L-678-39', 'L-980-5', 'LHS-2686', 'TRAPPIST-1']
instus = ['hst_stis']
modes = ['e140m']
for i in range(0,len(starnames)):
    print ('Processing star:', starnames[i])
    pattern = f'../mastDownload/HLSP/hlsp_muscles_{starnames[i].lower()}/hlsp_muscles_{instus[0]}_{starnames[i].lower()}_{modes[0]}*'
    matching_files = glob.glob(pattern)
    filename = matching_files[0]
    print (filename)
    folder_name = starnames[i]

    if not os.path.exists(folder_name):
        print ('creating folder:', folder_name)
        os.makedirs(folder_name)
    else:
        print ('folder exists:', folder_name)


    ### Template v-eps-eri
    params_start = {'filename':filename,
    'linelist':'DEM_goodlinelist_new.csv',
    'check_v_width':300.0,
    'delta_v_group':50.0,
    }

    params_auto_int = {
        'mc_samples':100,
        'window_width':3.0, ### angstrom
        'window_size':5,
        'step_size':1,
        'req_consec':1,
        'p_threshold':0.32,
        'max_moment_n':3,
        'savefig':True,
        }

    params_bg = {
        'max_auto_deg':5,  # Maximum degree to test for curvature
        'bg_offset_v':200.0,
        'bg_width_v': 300.0, 
        'exclusion_v': 80.0, 
        'clip_sigma': 5.0, 
        'max_iters': 7}

    star = Spectrum.from_fits(params_start['filename'])
    star.load_linelist(params_start['linelist'])
    star.group_lines(delta_v=params_start['delta_v_group'])

    if star.grouped_lines is not None:
        num_lines = len(star.grouped_lines.wavelength)
        pass1_limits = {}

        # ==========================================================================
        # PASS 1: Fast raw width estimation (No plotting)
        # ==========================================================================
        print("\n--- RUNNING PASS 1 (Raw Width Estimation) ---")
        for i in range(num_lines):
            center_wav = star.grouped_lines.wavelength[i]
            ion_name = star.grouped_lines.ion_name[i]
            print(f"\nLine: {ion_name} at {center_wav} Å")
            
            # Super fast MC just to establish boundaries
            line_res = star.auto_integrate_line(
                line_center=center_wav,
                window_size=params_auto_int['window_size'],  
                step_size=params_auto_int['step_size'],
                req_consec=params_auto_int['req_consec'], 
                p_threshold=params_auto_int['p_threshold'],
                bg_params=params_bg,
                mc_samples=params_auto_int['mc_samples'], 
                max_moment_n=params_auto_int['max_moment_n'],
                total_window_width=params_auto_int['window_width'],
                bg_method='auto_log'
            )
            
            if line_res is not None:
                pass1_limits[i] = (line_res['left_50th'], line_res['right_50th'])
            else:
                # Fallback if fit fails
                pass1_limits[i] = (center_wav - 0.5, center_wav + 0.5)

            # x_plot_width = 3
            # star.plot_spectrum(
            #     ref_wave=center_wav,
            #     wave_min=center_wav - x_plot_width,
            #     wave_max=center_wav + x_plot_width,
            #     # ylim=[-0.3e-13, 2e-13]
            # )
            # plt.show() 
        # ==========================================================================
        # PASS 2: Final Integration (Strict Masks & Global BG Exclusion)
        # ==========================================================================
        print("\n--- RUNNING PASS 2 (Strict Line Masking) ---")
        final_results = []
        
        # Collect all lines found in Pass 1 to exclude them from ALL background fits
        global_forbidden_regions = list(pass1_limits.values())
        line_ress = []  # Store results for CSV export
        for i in range(num_lines):
            center_wav = star.grouped_lines.wavelength[i]
            ion_name = star.grouped_lines.ion_name[i]
            print(f"\nLine: {ion_name} at {center_wav} Å")
            
            # # Calculate strict walls based on neighbors from Pass 1
            left_stop = pass1_limits[i-1][1] if i > 0 else -np.inf
            right_stop = pass1_limits[i+1][0] if i < (num_lines - 1) else np.inf
            

            line_res = star.auto_integrate_line(
                line_center=center_wav,
                window_size=params_auto_int['window_size'],  
                step_size=params_auto_int['step_size'],
                req_consec=params_auto_int['req_consec'], 
                p_threshold=params_auto_int['p_threshold'],
                bg_params=params_bg,
                mc_samples=params_auto_int['mc_samples'], 
                max_moment_n=params_auto_int['max_moment_n'],
                total_window_width=params_auto_int['window_width'],
                bg_method='auto_log',
                left_stop_wave=left_stop,                     # Stops the crawler
                right_stop_wave=right_stop,                   # Stops the crawler
                global_forbidden_regions=global_forbidden_regions  # Cleans the BG fit!
            )

            # Add this check to prevent the crash
            if line_res is None:
                print(f"Skipping {ion_name} at {center_wav} due to failed fit.")
                continue

            final_line = {'ion': ion_name, 'wl_center': center_wav, **line_res}
            
            print (final_line)
            line_ress.append(final_line)  # Store for CSV export

            # Plotting
            x_plot_width = 3
            star.plot_spectrum(
                ref_wave=center_wav,
                wave_min=center_wav - x_plot_width,
                wave_max=center_wav + x_plot_width,
                global_forbidden_regions=global_forbidden_regions,
                ylim='auto'#[-0.3e-13, 2e-13]
            )
            if params_auto_int['savefig']:
                plt.savefig(f"{star.target_name}/{center_wav:.2f}_{ion_name}.png", dpi=300)
            plt.close()
            # plt.show() 

        # ==========================================================================
        # 3. Export to CSV
        # ==========================================================================
        
        results_df = pd.DataFrame(line_ress)
        
        csv_filename = f'{star.target_name}/{star.target_name}_fluxes.csv'
        results_df.to_csv(csv_filename, index=False)
        print(f"\nSaved all results to {csv_filename}")
