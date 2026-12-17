# from Spectrum import Spectrum
import matplotlib.pyplot as plt
import numpy as np
import glob
import os
from integrator import *

starnames = ['GJ551']
instus = ['hst_stis']
modes = ['e140m']
parent_path = f'../mastDownload/HLSP'
for i in range(0,len(starnames)):
    print ('Processing star:', starnames[i])
    pattern = parent_path+f'/hlsp_muscles_{starnames[i].lower()}/hlsp_muscles_{instus[0]}_{starnames[i].lower()}_{modes[0]}*'
    matching_files = glob.glob(pattern)
    filename = matching_files[0]
    print (filename)
    folder_name = starnames[i]

    if not os.path.exists(folder_name):
        print ('creating folder:', folder_name)
        os.makedirs(folder_name)
    else:
        print ('folder exists:', folder_name)


    ### Template
    params_start = {'filename':filename,
    'linelist':'DEM_goodlinelist_new.csv',
    'delta_v_group':50.0, ### width in km/s that we will combine lines. If more than this number -> we will treat them as seperate line. If less than this number -> blend line
    }

    params_auto_int = {
        'mc_samples':100,   ### How many walkers do we wants? 100 is appropriate number
        'window_width':3.0, ### Working region (in angstrom) around line center from linelist
        'window_size':5,    ### How large (in pixel) that we want walkers to calculate chisq
        'step_size':1,      ### How many pixel per step outward
        'req_consec':1,
        'p_threshold':0.32, ### p_threshold to stop walker
        'max_moment_n':3,   ### What is the maximum moment do you want to calculate for each line?
        'savefig':True,   
        }

    params_bg = {
        'bg_method':'auto_log', ### background fitting 'auto_log' = try polynomial deg 0,1,2 if not satisfy try log, 'log' = only try log function, 'auto_poly' = try polynomial untill satisfy. int = polynomial that degree 
        'bg_offset_v':200.0,    ### starting of the offset in km/s from line center to be exclude from background fitting (consider potential part of the line) 
        'bg_width_v': 300.0,    ### the width in km/s from the offset outward to include as background
        'exclusion_v': 80.0,    ### width in km/s of lines that will form exclusion zone that will globally excluded from background fitting
        'clip_sigma': 5.0,      ### how many sigma from median background that will be cut (consider as outlier)
        'max_iters': 7          ### how many iteration to run sigma clipping
	} 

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
                bg_method=params_bg['bg_method']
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
                bg_method=params_bg['bg_method'],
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
