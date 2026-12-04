# Technical review

Reviewed on 4 December 2026. This review applies to the four notebooks supplied for this repository. Original files are preserved under `archive/executed/`; their hashes are recorded in `archive/manifest.json`.

## Corrections

| Finding | Change | Why it matters |
|---|---|---|
| Task 4 failed to save JSON and figures to Drive | Probe the output directory before training; write artifacts atomically; retry locally on filesystem failure | Completed training results can be saved when a mount becomes unavailable |
| Setup required Colab and forced a Drive mount | Optional Drive integration; configurable paths; local/CUDA/MPS/CPU support | The notebooks can run in local Jupyter as well as Colab |
| Task 1 and Task 4 called CUDA synchronization unconditionally | Backend-aware synchronization | CPU and Apple MPS inference timing no longer calls unavailable CUDA APIs |
| Task 4 inference timer included memory instrumentation | Stop the timer immediately after synchronized prediction | Inference latency excludes the subsequent activation-proxy forward pass |
| Disabled hybrid branches still owned trainable parameters | Instantiate inactive branches as parameter-free identity modules; reject disabling both | Ablation parameter totals count the actual active model |
| Archive extraction used unrestricted `extractall` and a shared cache | Copy only the six expected regular members into a content-specific cache | Avoid path traversal, symlinks, and accidental reuse of another archive |
| An invalid explicit dataset path silently triggered a download | Fail with a clear path error | A typo cannot silently change the input dataset |
| CIFAR pickle loading accepted arbitrary globals | Restricted CIFAR/NumPy unpickler plus layout validation | Reject unexpected serialized objects |
| Task 1 search sampled from the entire 50k training pool, including the later validation subset | Stratified search sample drawn only from the 45k partition; stratified folds | Final validation examples are excluded from hyperparameter search |
| Fold score used the maximum validation accuracy across epochs | Use the final-epoch score at the fixed search budget | Avoid another layer of selection on each fold's validation curve |
| Task 3 hardcoded a different CNN dropout setting from Task 1 | Read architecture and learning rate from Task 1 results | The augmentation comparison uses the selected baseline specification |
| Training metrics mixed dropout/augmentation/training-mode batch normalization with evaluation-mode validation metrics | Record online optimization metrics separately; evaluate clean training data after each epoch | Train/validation gaps are more directly comparable |
| Activation memory was described as what backpropagation stores | Label it as the sum of leaf-module output sizes; restore mode and remove hooks after measurement | This proxy can double-count views and omit autograd state/workspaces; it is not peak memory |
| Checkpoint copies and previous models stayed on the GPU | Copy best checkpoints to CPU and move retained comparison models to CPU | Reduce avoidable GPU memory retention; process-level peaks still need careful interpretation |
| Documentation claimed every augmented view was distinct and overfitting was guaranteed | Qualify both claims and remove fixed runtime promises | Transform draws may repeat and model size does not guarantee overfitting |
| Revised source would otherwise appear beside stale outputs | Clear outputs in the reviewed edition and preserve original files separately | Historical measurements are not misrepresented as results of corrected code |

## Interpretation limits

- The original accuracy outputs are user-supplied measurements; they were not independently reproduced during this review. No new full CIFAR-10 training results are claimed.
- The corrected split, scoring rule, deterministic backend settings, branch initialization, augmentation configuration, and metric convention can change numerical results. Rerun all four notebooks before preparing a report about the reviewed edition.
- Fixed mean/std constants describe CIFAR-10's training distribution. Strict fold-only preprocessing would fit them anew inside each fold; that change is not part of this edition.
- The CUDA peak is process allocation, including resident datasets and other live tensors. It is neither isolated model memory nor peak system RAM. The layer-output sum is only a structural diagnostic.
- Epoch timing measures optimization, excluding the clean-train and validation passes. Augmented loader timing includes CPU transform/loading work, so compare it as pipeline cost rather than pure architecture throughput.
- Task 2's onset detector returns the first two-epoch window whose validation loss is more than 2% above the running minimum and whose ending training loss is below the loss before the window. It does not require monotonic decrease at every step. A later new validation minimum can still occur.
- Task 2 reports test results for multiple predeclared treatments and checkpoints. Treat these as descriptive comparisons; choosing a winning treatment or epoch from test results would turn the test set into a selection set.
- Task 3's transform ablations require `ABLATION=True`. The full pipeline includes occasional vertical flips; that is an experimental choice, not a universal image-label invariance.
- The MLP matrix product ignores ReLU gates and biases. It is an illustrative linear weight product, not an exact class template. Gradient saliency reflects local sensitivity, not causal attribution.
- The hybrid uses a shared CNN stem and token/channel-mixing MLPs. Its branch ablations are not parameter-matched. A single training seed cannot establish a reliable architectural advantage.
- The original nickname “ConvMixer-Fusion” could imply equivalence with a published architecture. The reviewed title is descriptive: “CNN–Mixer Fusion.”

## Verification performed

1. Validated the four reviewed notebook schemas and compiled every Python cell.
2. Verified archived file checksums against the uploaded originals.
3. Passed 12 functional tests, including forward/backward passes for all model types, active ablation parameters, CPU training/checkpoint selection, clean evaluation metrics, stratified CV separation, output fallback, safe archive handling, and threshold patience.
4. Executed all experiment and plotting cells on a small synthetic dataset with reduced search/training budgets. Synthetic accuracies are not retained as project results.
5. Loaded all six batches from the supplied official CIFAR-10 archive with the reviewed loader; verified image shapes and per-class counts.
6. Kept the exact submitted execution outputs in the archive, including the two Task 4 permission errors.

The tests validate implementation behavior at small scale. They do not establish full-dataset convergence, training time, GPU memory limits, or the accuracy of a fresh training run.
