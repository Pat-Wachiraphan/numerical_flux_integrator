This code numerically find fluxes of spectral lines. This code was originally wrote for hlsp_muscles but should be transferable to others.
The algorithm is based on rolling window chisq statistic. 
Asking a question that "Given p value, is this window a part of the background or not" and walker will walk outward both direction from line center.

File contains:
- `integrator.py` is the main code base
- `main.py` is a wrapper to run code
- `DEM_goodlinelist_new` is line list that we need to try finding flux.

To run this code
1. Dependencies are in `.yml` file
2. Change `parent_path` and if necessary `pattern` = filename in `main.py`
3. Change `params_start`, `params_auto_int`, `params_bg`
