# Final multiscene results

## Experimental scope

The completed study evaluates the unpruned 3DGS baseline and four pruning rankings on the Mip-NeRF 360 Bicycle, Garden, and Room scenes. Pruned runs resume from the scene's common iteration-15,000 checkpoint, prune at iterations 16,000, 20,000, and 24,000, and continue optimization through iteration 30,000. Every method is evaluated at 75%, 50%, and 25% of the checkpoint Gaussian count. This gives 3 baselines plus 36 pruning runs, or 39 evaluated configurations.

The methods are:

- `random`: uniformly random ranking.
- `opacity`: learned opacity only.
- `opacity_volume`: robustly normalized opacity multiplied by robustly normalized spatial volume.
- `importance`: opacity × volume × `log1p` of accumulated, normalized screen-space position-gradient activity.

All comparisons at a given scene and retention use exactly the same final Gaussian count. PSNR and SSIM are higher-is-better; LPIPS is lower-is-better.

## Baselines

| Scene | PSNR (dB) | SSIM | LPIPS | Gaussians | PLY (MiB) |
|---|---:|---:|---:|---:|---:|
| Bicycle | 25.136 | 0.7473 | 0.2422 | 4,770,285 | 1128.2 |
| Garden | 27.419 | 0.8577 | 0.1216 | 4,229,557 | 1000.3 |
| Room | 31.740 | 0.9278 | 0.1958 | 1,250,447 | 295.7 |

## Cross-scene means

| Retained | Ranking | Mean PSNR | Mean SSIM | Mean LPIPS |
|---:|---|---:|---:|---:|
| 75% | Random | 28.000 | 0.8400 | 0.1948 |
| 75% | **Opacity** | **28.088** | **0.8441** | **0.1870** |
| 75% | Opacity × volume | 27.939 | 0.8387 | 0.1956 |
| 75% | Full importance | 28.018 | 0.8423 | 0.1906 |
| 50% | Random | 27.823 | 0.8324 | 0.2107 |
| 50% | **Opacity** | **28.034** | **0.8423** | **0.1935** |
| 50% | Opacity × volume | 27.326 | 0.8041 | 0.2379 |
| 50% | Full importance | 27.665 | 0.8238 | 0.2179 |
| 25% | Random | 27.444 | 0.8128 | 0.2475 |
| 25% | **Opacity** | **27.691** | **0.8248** | **0.2285** |
| 25% | Opacity × volume | 26.040 | 0.7317 | 0.3288 |
| 25% | Full importance | 26.675 | 0.7615 | 0.2953 |

![Mean PSNR, SSIM, and LPIPS against retention](../results/figures/multiscene_metrics.png)

## Interpretation

The original hypothesis is rejected: the full multiplicative importance score does not outperform opacity-only or random ranking at aggressive compression. Opacity-only is the strongest and most stable method on all three scenes. At 25% retention, it removes 75% of the Gaussian primitives and PLY storage while reducing mean PSNR by only 0.407 dB from the three-scene baseline mean.

The ablation still provides a useful secondary result. At 25% retention, adding gradient activity to opacity × volume improves PSNR by 0.814 dB on Bicycle, 0.533 dB on Garden, and 0.557 dB on Room. The mean improvement is 0.635 dB, accompanied by +0.0299 SSIM and −0.0336 LPIPS. Thus, gradient activity carries useful information, but an unweighted multiplicative volume factor can suppress otherwise valuable Gaussians.

![Matched experiment renderings at 25% retention](../results/figures/multiscene_qualitative_all_methods.png)

Individual Bicycle, Garden, and Room renderings for every method are available in [`results/qualitative/`](../results/qualitative/). The CSV in `results/multiscene_summary.csv` contains every scene-level metric, count, and PLY size used in the report. All qualitative images are direct experiment outputs; they are not AI-generated.
