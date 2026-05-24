# An example of read in the data and train the model. The runner is implemented, while the model used for training need your implementation.
import mynn as nn
from draw_tools.plot import plot

import numpy as np
from struct import unpack
import gzip
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend for headless environments
import matplotlib.pyplot as plt
import pickle
import os

# fixed seed for experiment
np.random.seed(309)

output_dir = r'./outputs'
os.makedirs(output_dir, exist_ok=True)

train = 'MLP'  # 'MLP' or 'CNN'


train_images_path = r'.\dataset\MNIST\train-images-idx3-ubyte.gz'
train_labels_path = r'.\dataset\MNIST\train-labels-idx1-ubyte.gz'

with gzip.open(train_images_path, 'rb') as f:
        magic, num, rows, cols = unpack('>4I', f.read(16))
        train_imgs=np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 28*28)
    
with gzip.open(train_labels_path, 'rb') as f:
        magic, num = unpack('>2I', f.read(8))
        train_labs = np.frombuffer(f.read(), dtype=np.uint8)


# choose 10000 samples from train set as validation set.
idx = np.random.permutation(np.arange(num))
# save the index.
with open('idx.pickle', 'wb') as f:
        pickle.dump(idx, f)
train_imgs = train_imgs[idx]
train_labs = train_labs[idx]
valid_imgs = train_imgs[:10000]
valid_labs = train_labs[:10000]
train_imgs = train_imgs[10000:]
train_labs = train_labs[10000:]

# normalize from [0, 255] to [0, 1]
train_imgs = train_imgs / train_imgs.max()
valid_imgs = valid_imgs / valid_imgs.max()


if train == 'MLP':
        linear_model = nn.models.Model_MLP([train_imgs.shape[-1], 128, 10], 'ReLU', [1e-4, 1e-4])
        optimizer = nn.optimizer.MomentGD(init_lr=0.05, model=linear_model, momentum=0.9)
        scheduler = nn.lr_scheduler.MultiStepLR(optimizer=optimizer, milestones=[800, 2400, 4000], gamma=0.5)
        loss_fn = nn.op.MultiCrossEntropyLoss(model=linear_model, max_classes=train_labs.max()+1)

        runner = nn.runner.RunnerM(linear_model, optimizer, batch_size=128, metric=nn.metric.accuracy, 
                                   loss_fn=loss_fn, scheduler=scheduler)

        runner.train([train_imgs, train_labs], [valid_imgs, valid_labs], num_epochs=3, log_iters=100,
                   save_dir=r'./best_models', early_stopping_patience=3, early_stopping_min_delta=1e-4)

        linear_model.save_model(r'./saved_models/MLP_model_params3.pickle')

        _, axes = plt.subplots(1, 2)
        axes.reshape(-1)
        _.set_tight_layout(1)
        plot(runner, axes)

        output_path = os.path.join(output_dir, 'mlp_training_plot.png')
        plt.savefig(output_path)
        print(f'Saved training plot to {output_path}')
        plt.close()

        linear_model.visual_weights1(save_path=output_dir)


elif train == 'CNN':
        # 1. Reshape the data for CNN input: [batch, channels, H, W]
        train_imgs_cnn = train_imgs.reshape(-1, 1, 28, 28)
        valid_imgs_cnn = valid_imgs.reshape(-1, 1, 28, 28)

        # 2. Define the CNN model configuration:
        conv_list = [(1, 2, 3, 1, 1), (2, 4, 3, 1, 1)]  # list of (in_channels, out_channels, kernel_size, stride, padding)
        # Calculate the flattened size after convolutions:
        # Input: 28x28, Conv1 (p=1): 28x28, Conv2: 28x28, Flatten: 4*28*28 = 3136
        fc_list = [4*28*28, 128, 10]  # fully connected layers
        cnn_model = nn.models.Model_CNN(conv_list, fc_list, 'ReLU', [1e-4, 1e-4])

        # 3. Set up optimizer, scheduler, and loss function:
        optimizer = nn.optimizer.SGD(init_lr=0.01, model=cnn_model)  # Lower LR for CNN
        scheduler = nn.lr_scheduler.MultiStepLR(optimizer=optimizer, milestones=[800, 2400, 4000], gamma=0.5)
        loss_fn = nn.op.MultiCrossEntropyLoss(model=cnn_model, max_classes=train_labs.max()+1)

        # 4. Create runner and train with a larger batch size for faster CNN training.
        runner = nn.runner.RunnerM(cnn_model, optimizer, batch_size=128, metric=nn.metric.accuracy, 
                                   loss_fn=loss_fn, scheduler=scheduler)
        runner.train([train_imgs_cnn, train_labs], [valid_imgs_cnn, valid_labs], num_epochs=3, 
                     log_iters=100, save_dir=r'./best_models')

        # 5. Plot results:
        _, axes = plt.subplots(1, 2)
        axes.reshape(-1)
        _.set_tight_layout(1)
        plot(runner, axes)
        output_path = os.path.join(output_dir, 'cnn_training_plot.png')
        plt.savefig(output_path)
        print(f'Saved training plot to {output_path}')
        plt.close()

        cnn_model.visual_kernels(save_path=output_dir)


else:
        raise NotImplemented