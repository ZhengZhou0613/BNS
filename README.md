# Designs for experiments with branching and nested factors: From prediction to interpretation

Run `reproduce.py` to reconstruct the designs and reproduce the numerical results in the paper and supplement. The analysis uses the 108 recorded CNN responses included here. Once the four Python packages are installed, the entire analysis runs offline on a CPU. It needs neither PyTorch nor the MNIST images.

## Run the analysis

Extract the whole archive. Open a terminal in the folder containing this README and `reproduce.py`. Use a clean 64-bit Python 3.12 environment. If needed, create one with `python -m venv .venv` and activate it with `source .venv/bin/activate` on Linux or macOS, or `.venv\Scripts\activate.bat` in Windows Command Prompt.

```sh
python -m pip install -r requirements.txt
python reproduce.py --out results/paper
```

The analysis took about half a minute on the Linux system used for verification, excluding installation. Look for **`results/paper/SUCCESS.txt`** and `results/paper/reproduction.log`. The log includes package versions, checks of 33 input files, the point-by-point allocation checks, regeneration of all 108 CNN settings and a comparison with 21 archived analysis files.

Use a new or empty output folder for each run. For a repeat run, `python reproduce.py` automatically creates a timestamped folder. Keep assertions enabled. If an input checksum fails, extract a fresh copy before rerunning. Opening and resaving a CSV in a spreadsheet can change its bytes.

## Find the results

All paths in the table are relative to `results/paper/`. The factor settings and the run-size comparison in Example 4 are unnumbered in the main paper.

| In the paper | Output | What to compare |
|---|---|---|
| Examples 1–3 | `examples1_3/examples_summary.csv` | Support sizes, integer counts, parameter counts and determinants. The individual arrays are in the same folder. |
| Table 1 | `examples1_3/table1_branches.csv` and `examples1_3/table1.csv` | Ten branch combinations and their expansion into 51 points. The column `count` gives the multiplicities for 54 runs. |
| Section 3.4 | `examples1_3/star_27.csv`, `triangle_27.csv` and `rewired_81.csv` in the same folder | For the nine displayed rows, fix block 1 at the inactive setting in the star design and read the nested settings of blocks 2–5. |
| Example 4, factor settings and weights | `example4/continuous_Product.csv`, `example4/continuous_Vertex.csv` and `example4/branch_allocations.csv` | The factor ranges are inputs. See the [factor key](Designs/Section43/README.md) for the physical settings, level weights and coding. |
| Example 4, run sizes and efficiencies | `example4/main_table.csv` | Both designs at 29, 58, 145 and 290 runs. |
| Table 2 | `cnn/analysis/table2_domain.csv` | The seven factors, physical ranges and activation rules. |
| Table 3 | `cnn/paper_tables/table3_model_fit.csv` | R-squared, adjusted R-squared, AIC and BIC for nine fits. Compare models within a design. |
| Table 4 | `cnn/paper_tables/table4_precision.csv` | D-efficiency in percent, VIF, residual SD, interval widths and counts of significant terms. |
| Table 5 | `cnn/paper_tables/table5_interactions.csv` | Six interactions in paper order, conventional intervals, BH and HC3 results. |
| Table 6 | `cnn/paper_tables/table6_bn_gain.csv` | Mean accuracies and gains from BN for the four SGD settings, including the three decay states. |
| Table 7 | `cnn/paper_tables/table7_bn_contrast.csv` | Gain at the higher learning rate minus gain at the lower rate, confidence intervals and standard errors. |
| Table S1 | `example4/table_S1_d_efficiency.csv` | Five allocations at four run sizes. |
| Table S2 | `cnn/paper_tables/table_S2_bn_gain_by_decay.csv` | Gains at each learning rate and their differences by decay state. |

For Tables 3–7 and S2, use **`cnn/paper_tables/`**. The separate `cnn/analysis/` folder contains the model matrices and diagnostics used for cross-checking. Its Table 5 is sorted by p-value and its Table 6 gives averages across decay states. Match coefficients by term when comparing files.

The CNN files retain additional decimal places. Differences in accuracy are in percentage points. Two values in particular can be sensitive to floating-point rounding. The estimate for `S3*b1` in Table 5 is −0.4125 (printed as −0.413). The third mean gain in Table 6 is 0.175 (printed as 0.18). Floating-point output may differ from either exact value in the last few digits.

## Other numerical results

- **Supplement Sections 2.1–2.2.** In `examples1_3/`, see `additive_18.csv` and `fixed_array_feasibility.csv` for the 18-run array and the 54-run minimum with fixed conditional arrays. Search `reproduction.log` for `check_six.py` to see the two six-run selection sequences and their ranks.
- **Supplement Section 2.3.** In `example4/`, `proposition_S1_model_matrix.csv` contains the 45,360-run reference. See `checks.csv` and `selection_order.csv` for the allocations, `random_samples.csv` for the 400 random draws and `exchanges.csv` for the eight exchanges. The latter starts at step zero. The first exchange gives 81.174989632864%, displayed as 81.17%.
- **Section 5 and Supplement Section 3.** In `cnn/paper_tables/`, see `branch_counts.csv`, `unit_se_comparison.csv`, `coefficients.csv`, `all_16_interactions.csv` and `model_ranks.csv`. The alternative design in `cnn/alternative_unobserved.csv` is a proposed follow-up with no observations. Its ranks are calculated from the settings alone.

The log also includes a cross-check of 1,098 interaction graphs on two to five blocks. This check runs automatically and requires no extra input.

## CNN data and optional training

The input for the fitted models is [all_training_responses.csv](reproducibility/cnn/results/all_training_responses.csv). The pair `(design, exp_id)` identifies a row. Each design has 36 rows. `final_accuracy` is peak evaluation accuracy on the 0–100 scale. The labels `proposed` and `optimal` both refer to the D-optimal design. The analysis reconstructs predictors from the physical inputs, including batch sizes 32 and 64 coded as −1 and +1, respectively. Use `batch_size` rather than the generator column `S2`, whose orientation varies by design. Inactive nested terms are set to zero.

To fit just the CNN models and calculate Tables 3–7 and S2, run `python reproduce_cnn.py results/cnn_only` from the package root. This shortcut omits the design and archive checks.

For a new training experiment, see the [CNN instructions](reproducibility/cnn/README.md). New training requires PyTorch, torchvision and a separate MNIST download. Software, hardware and numerical differences can change the recorded peaks. The paper uses the supplied observations.

Tested with Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0 and SymPy 1.14.0 on Linux.
