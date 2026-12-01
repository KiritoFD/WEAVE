# R4 asset backup

The tar archive is a self-contained, CPU-only snapshot of 4,689 files plus its embedded SHA manifest. All 4,400 ordered training RGB images are included with an ID-to-tar-member index. It includes the final E/P/S10 checkpoints, teacher and real-endpoint pools, train/holdout/test caches, CNX Stiefel and existing K8 bank/core indices, source/preprocessing audit reports, raw C64/Q32 cache, evaluation inputs and local referee backbones.

The archive SHA256 was computed independently on 4090 and locally and matches: `95b754fafa3879ea67f7dbcdd2e672853b3813f551eb5b1db7545333d17ba790`. Size is 10,246,676,480 bytes. The tar lists 4,690 unique members: all 4,689 manifest paths plus `manifest.json`; missing and extra members: 0.

Two unavailable optional historical artifacts are recorded in `manifest.json`: the original K8 cluster labels/raw feature membership evidence, and pair-aligned teacher RGB targets. The existing exact bank/core indices are backed up. Source photographs are not relabeled as teacher RGB. Neither gap blocks ordinary R4 E/P tuning.

No archive was extracted in place; there is only one 9.54 GiB archive copy locally. Remote archive remains at `/root/Workspace/WEAVE/backups/r4_assets_20261129_2303/r4_training_assets.tar`.
