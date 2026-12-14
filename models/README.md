# StructUnet checkpoints

Download the weights from the [shared data and model folder](https://drive.google.com/drive/folders/15VAdY8AYT4Z6OosgDE6-HZ-c1UZ5YQeW?usp=sharing) and place the `.pth` files in this directory. Run the commands below from the repository root.

| Checkpoint | Input channels | Training split | Selection |
| --- | --- | --- | --- |
| `StructUnet8_dataA.pth` | 8 | `split_A` | Default |
| `StructUnet16_dataA.pth` | 16 | `split_A` | `--input_dim 16` |
| `StructUnet8_dataB.pth` | 8 | `split_B` | `-m models/StructUnet8_dataB.pth` |
| `StructUnet16_dataB.pth` | 16 | `split_B` | `--input_dim 16 -m models/StructUnet16_dataB.pth` |

All four models use 64 hidden channels. Split A uses sequence similarity clusters to select training data within each RNA family. Split B randomly assigns sequences within each family.

## Choosing a checkpoint

```bash
python scripts/predict.py -i GGGAAACCC
python scripts/predict.py -i GGGAAACCC --input_dim 16
python scripts/predict.py -i GGGAAACCC --input_dim 16 -m models/StructUnet16_dataB.pth
```

The same options apply to `predict_dataset.py` and `evaluate_dataset.py`. Match `--input_dim` to both the checkpoint and the HDF5 dataset. See the [usage guide](../README.md#usage) for conversion, training and evaluation examples.
