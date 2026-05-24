### Start Up

First look into the `dataset_explore.ipynb` and get familiar with the data.

### Codes need your implementation

1. `op.py` 
   Implement the forward and backward function of `class Linear`
   Implement the `MultiCrossEntropyLoss`. Note that the `Softmax` layer could be included in the `MultiCrossEntropyLoss`.
   Try to implement `conv2D`, do not worry about the efficiency.
   You're welcome to implement other complicated layer (e.g.  ResNet Block or Bottleneck)
2. `models.py` You may freely edit or write your own model structure.
3. `mynn/lr_scheduler.py` You may implement different learning rate scheduler in it.
4. `MomentGD` in `optimizer.py`
5. Modifications in `runner.py` if needed when your model structure is slightly different from the given example.

### Dataset Preparation.

Create new folder /dataset, and download /MNIST within the folder, directory as follows:

```text
 main/
 ├── dataset/
      └── MNIST/
            ├── t10k-images-idx3-ubyte.gz
            ├── t10k-labels-idx1-ubyte.gz
            ├── train-images-idx3-ubyte.gz
            └── train-labels-idx1-ubyte.gz
```

### Train the model.

Open test_train.py, modify parameters and run it.

If you want to train the model on your own dataset, just change the values of variable *train_images_path* and *train_labels_path*

### Test the model.

Open test_model.py, specify the saved model's path and the test dataset's path, then run the script, the script will output the accuracy on the test dataset.

### Project Structure.

```text
 main/
 ├── README.md
 ├── test_model.py
 ├── test_train.py
 ├── weight_visualization.py
 ├── best_models/
 ├── dataset/
 │   └── MNIST/
 │        └── README.md
 ├── draw_tools/
 │   ├── draw.py
 │   └── plot.py
 ├── figs/
 ├── mynn/
 │   ├── __init__.py
 │   ├── lr_scheduler.py
 │   ├── metric.py
 │   ├── models.py
 │   ├── op.py
 │   ├── optimizer.py
 │   └── runner.py
 ├── outputs/
 └── saved_models/
```
