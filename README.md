# ReMAP

Python 3.12, PyTorch 2.3.0, PyTorch Geometric 2.5.3, NumPy 1.26.4, pandas 2.2.2, NetworkX and tqdm.

Run the following command in a directory containing UAI instances and the three Python files.

```sh
python exp_remap.py --data-path .
```

The input can also be a single UAI file. Use `--help` for the available options.

`best_rounded_energy` is the lowest discrete energy found during optimization. `best_relaxed_loss` is the minimum continuous training loss.
