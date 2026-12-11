# data/

Everything in this folder except this file is ignored by git.

Put the AVM-SLAM dataset here after downloading from the Google Drive link in `docs/DATASET.md`:

```
data/avm_slam/data1/Camera0/Data/Image/*.png   (and Camera1, Camera2, Camera3, BEV, IMU, Wheel)
data/avm_slam/stitch.json
data/avm_slam/param.yaml
```

Blender renders go to `data/sim/<scene-name>/`.
