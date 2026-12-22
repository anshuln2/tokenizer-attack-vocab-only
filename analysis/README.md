# Recovering a mixture from a BPE vocabulary

This browser report brings together the synthetic and RedPajama experiments, the LP update fields, the effect of sampling and averaging, and direct vocabulary search. All ten starting seeds and the five synthetic targets are included.

## Open the interactive report

1. [Download the simulation_replay branch as a ZIP](https://github.com/anshuln2/tokenizer-attack-vocab-only/archive/refs/heads/simulation_replay.zip) and extract it, or use an existing checkout of that branch.
2. From the repository root, run the following command with Python 3.

   ```sh
   python3 -m http.server 8765 --bind 127.0.0.1 --directory analysis
   ```

3. Open [the consolidated report](http://127.0.0.1:8765/html/update.html) in a desktop browser. Press Ctrl+C in the terminal when finished.

The browser loads plots and data from the local server. Opening the HTML by double-clicking can block those requests. No training, package installation, or dataset download is needed.

## Highlights

- [Click a mixture](http://127.0.0.1:8765/html/update.html#simplex) to see how many target spellings it recovers.
- [Compare trajectories](http://127.0.0.1:8765/html/update.html#original-trajectories) and [replay the merges](http://127.0.0.1:8765/html/update.html#merge-viewer) that produced the vocabulary. The replay has a fixed seed of 7304.
- [Zoom into paired LP fields](http://127.0.0.1:8765/html/update.html#dense-fields) to compare exact input weights with the mean of 128 sampled proposals.
- [Compare batch sizes and Gaussian simulations](http://127.0.0.1:8765/html/update.html#gaussian) or [inspect the average of incorrect estimates](http://127.0.0.1:8765/html/update.html#balance).
- [Explore direct search](http://127.0.0.1:8765/html/update.html#search), [the hybrid on real text](http://127.0.0.1:8765/html/update.html#hybrid) and [all five synthetic targets](http://127.0.0.1:8765/html/update.html#targets).

## Preview

The upper maps show the vocabulary mismatch for each target. White outlines approximate exact matches. Each strip below compares ten seeds. Pale blue marks an exact match. The first group scores the last iterate and the second scores the trajectory average.

![Five targets and their seed-level outcomes](plots/mixtures/overview.webp)

## About this snapshot

The [main HTML file](html/update.html) links to the individual reports and research notes. Earlier notes describe experiments at the time they were written. The consolidated report includes the completed multi-target comparison.

The files here are a portable snapshot of the analysis. The local experiment archives and raw corpora are excluded. The linked averaging script is included for inspection. Refreshing the snapshot with `python analysis/export.py` requires Pillow and the original working tree's complete `outputs/analysis/` directory. It checks the decoded pixels when converting each plot to lossless WebP.
