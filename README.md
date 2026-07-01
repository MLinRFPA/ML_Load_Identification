# ML Load Identification Inference Package

This repository contains a standalone inference-only package for the paper model.
It can be cloned into any folder and run there without editing hard-coded local paths.

## Files

- `run_inference.py`: simple script entry point
- `mat_input.py`: MATLAB `.mat` input loader
- `model_runner.py`: model loading, tensor preparation, and batched inference
- `cnn_model.py`: local `CNNModel2c` definition used by the checkpoint
- `plot_utils.py`: local plotting and Excel export helper

## Expected input data

The input `.mat` file is expected to contain:

- `XTrain`: MATLAB struct with feature fields
- optionally `YTrain`: target array with shape `[n_samples, 2]`

The feature fields are stacked into an array with shape:

`[n_channels, n_pav, n_freq, n_samples]`

This matches the format used by the existing training code.

## Typical usage

```powershell
python run_inference.py
```

Edit the top of `run_inference.py` to set:

- `input_mat`
- `model_filename`
- `show_plot`

By default, the script resolves paths relative to `run_inference.py` itself:

- `testdata/test_data_set_1.mat`
- `checkpoints/model_trial_000_53.8dB.pth`
- `outputs/`

That means another user can clone the repository anywhere on their machine and run it
without knowing your original folder path.

## Output

The script prints sample-wise prediction results and saves:

- a polar plot PNG
- an Excel file with plotted data

## Notes

- The current script selects `eSTA` and `eGD` by field name.
- The input `.mat` should include `YTrain` if you want RMSE and true-vs-predicted display.
- Local IDE settings, caches, and generated outputs are excluded by `.gitignore`.
