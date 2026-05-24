from .op import *
import pickle
import matplotlib.pyplot as plt
import numpy as np
import os

class Model_MLP(Layer):
    """
    A model with linear layers. We provied you with this example about a structure of a model.
    """
    def __init__(self, size_list=None, act_func=None, lambda_list=None):
        self.size_list = size_list
        self.act_func = act_func

        if size_list is not None and act_func is not None:
            self.layers = []
            for i in range(len(size_list) - 1):
                layer = Linear(in_dim=size_list[i], out_dim=size_list[i + 1])
                if lambda_list is not None:
                    layer.weight_decay = True
                    layer.weight_decay_lambda = lambda_list[i]
                if act_func == 'Logistic':
                    raise NotImplementedError
                elif act_func == 'ReLU':
                    layer_f = ReLU()
                self.layers.append(layer)
                if i < len(size_list) - 2:
                    self.layers.append(layer_f)

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        assert self.size_list is not None and self.act_func is not None, 'Model has not initialized yet. Use model.load_model to load a model or create a new model with size_list and act_func offered.'
        outputs = X
        for layer in self.layers:
            outputs = layer(outputs)
        return outputs

    def backward(self, loss_grad):
        grads = loss_grad
        for layer in reversed(self.layers):
            grads = layer.backward(grads)
        return grads

    def load_model(self, param_list):
        with open(param_list, 'rb') as f:
            param_list = pickle.load(f)
        self.size_list = param_list[0]
        self.act_func = param_list[1]

        self.layers = []
        for i in range(len(self.size_list) - 1):
            layer = Linear(in_dim=self.size_list[i], out_dim=self.size_list[i + 1])
            layer.W = param_list[i + 2]['W']
            layer.b = param_list[i + 2]['b']
            layer.params['W'] = layer.W
            layer.params['b'] = layer.b
            layer.weight_decay = param_list[i + 2]['weight_decay']
            layer.weight_decay_lambda = param_list[i + 2]['lambda']
            if self.act_func == 'Logistic':
                raise NotImplemented
            elif self.act_func == 'ReLU':
                layer_f = ReLU()
            self.layers.append(layer)

            if i < len(self.size_list) - 2:
                if self.act_func == 'ReLU':
                    self.layers.append(ReLU())
                elif self.act_func == 'Logistic':
                    raise NotImplemented
        
    def save_model(self, save_path):
        param_list = [self.size_list, self.act_func]
        for layer in self.layers:
            if layer.optimizable:
                param_list.append({'W' : layer.params['W'], 'b' : layer.params['b'], 'weight_decay' : layer.weight_decay, 'lambda' : layer.weight_decay_lambda})
        
        with open(save_path, 'wb') as f:
            pickle.dump(param_list, f)

    def visual_weights1(self, save_path):
        first_linear = next((layer for layer in self.layers if isinstance(layer, Linear)), None)
        if first_linear is None:
            raise RuntimeError('No linear layer found in the model to visualize.')

        ws = first_linear.params.get('W')
        if ws is None:
            raise RuntimeError('First layer weights not found.')

        num = ws.shape[1]
        if num > 100:
            print(f"Too many neurons ({num}) to visualize, showing only the first 64.")
            ws = ws[:, :64]
            num = 64

        cols = int(np.ceil(np.sqrt(num)))
        rows = int(np.ceil(num / cols))

        plt.figure(figsize=(cols, rows))
        plt.suptitle('Visualization of w1 Weights')

        for i in range(num):
            w = ws[:, i]
            try:
                w = w.reshape(28, 28)
            except ValueError:
                raise ValueError('Unable to reshape first layer weights to 28x28. Check the input dimension of the model.')
            plt.subplot(rows, cols, i + 1)
            plt.imshow(w, cmap='gray')
            plt.title(f'Neuron {i+1}', fontsize=6)
            plt.axis('off')

        plt.tight_layout()
        if save_path:
            os.makedirs(save_path, exist_ok=True)
            plt.savefig(os.path.join(save_path, 'w1_visualize.png'))
        plt.close()
        

class Flatten(Layer):
    def __init__(self):
        super().__init__()
        self.input_shape = None
        self.optimizable = False

    def __call__(self, x):
        return self.forward(x)

    def forward(self, x):
        self.input_shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, grad):
        return grad.reshape(self.input_shape)



class Model_CNN(Layer):
    """
    A model with conv2D layers. Implement it using the operators you have written in op.py
    """
    def __init__(self, conv_list=None, fc_list=None, act_func=None, lambda_list=None):
        self.conv_list = conv_list
        self.fc_list = fc_list
        self.act_func = act_func
        self.lambda_list = lambda_list

        self.layers = []

        if conv_list is not None and fc_list is not None and act_func is not None:
            self._build_model()

    def _build_model(self):
        self.layers = []

        # Conv layers
        for in_c, out_c, k, s, p in self.conv_list:
            conv = conv2D(in_c, out_c, k, s, p)
            self.layers.append(conv)

            if self.act_func == 'ReLU':
                self.layers.append(ReLU())

        # Flatten
        self.layers.append(Flatten())

        # FC layers
        for i in range(len(self.fc_list) - 1):
            fc = Linear(self.fc_list[i], self.fc_list[i + 1])

            if self.lambda_list is not None:
                fc.weight_decay = True
                fc.weight_decay_lambda = self.lambda_list[i]

            self.layers.append(fc)

            if i < len(self.fc_list) - 2:
                if self.act_func == 'ReLU':
                    self.layers.append(ReLU())

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        out = X
        for layer in self.layers:
            out = layer(out)
        return out

    def backward(self, loss_grad):
        grad = loss_grad
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def clear_grad(self):
        for layer in self.layers:
            if hasattr(layer, 'clear_grad'):
                layer.clear_grad()

    def save_model(self, save_path):
        param_list = [self.conv_list, self.fc_list, self.act_func]

        for layer in self.layers:
            if hasattr(layer, 'optimizable') and layer.optimizable:
                param_list.append({
                    'W': layer.params['W'],
                    'b': layer.params['b'],
                    'weight_decay': layer.weight_decay,
                    'lambda': layer.weight_decay_lambda
                })

        with open(save_path, 'wb') as f:
            pickle.dump(param_list, f)

    def load_model(self, load_path):
        with open(load_path, 'rb') as f:
            param_list = pickle.load(f)

        self.conv_list, self.fc_list, self.act_func = param_list[:3]

        # 重建结构
        self._build_model()

        idx = 3
        for layer in self.layers:
            if hasattr(layer, 'optimizable') and layer.optimizable:
                layer.W = param_list[idx]['W']
                layer.b = param_list[idx]['b']
                layer.params['W'] = layer.W
                layer.params['b'] = layer.b
                layer.weight_decay = param_list[idx]['weight_decay']
                layer.weight_decay_lambda = param_list[idx]['lambda']
                idx += 1

    def visual_kernels(self, save_path='/outputs'):
        """Visualize kernels of the first convolutional layer and save to disk.
        Supports kernels with shape (out_c, in_c, kh, kw) or (kh, kw, in_c, out_c).
        If the input channels > 1 and != 3, kernels are averaged across input channels.
        """
        first_conv = next((layer for layer in self.layers if isinstance(layer, conv2D)), None)
        if first_conv is None:
            raise RuntimeError('No conv layer found in the model to visualize.')

        W = None
        # Try to get weights from params or attributes
        if hasattr(first_conv, 'params') and isinstance(first_conv.params, dict):
            W = first_conv.params.get('W')
        if W is None and hasattr(first_conv, 'W'):
            W = first_conv.W

        if W is None:
            raise RuntimeError('First conv layer weights not found.')

        W = np.array(W)
        if W.ndim != 4:
            raise ValueError(f'Conv kernel expected to be 4D, got shape {W.shape}')

        # Detect layout. Prefer (out_c, in_c, kh, kw) when possible.
        # If middle dims look like kernel size (small numbers), assume (out_c,in_c,kh,kw).
        if W.shape[2] <= 11 and W.shape[3] <= 11:
            kernels = W
        else:
            # try transpose from (kh,kw,in_c,out_c) -> (out_c,in_c,kh,kw)
            kernels = W.transpose(3,2,0,1)

        out_c, in_c, kh, kw = kernels.shape

        # Prepare images: for multi-channel inputs, convert to RGB if in_c==3,
        # otherwise average across input channels to produce grayscale.
        imgs = []
        for o in range(out_c):
            k = kernels[o]
            if in_c == 1:
                img = k[0]
            elif in_c == 3:
                # k shape (in_c, kh, kw) -> (kh, kw, 3)
                img = np.transpose(k, (1, 2, 0))
                # normalize to 0-1 for display
                img = (img - img.min()) / (img.max() - img.min() + 1e-9)
            else:
                img = k.mean(axis=0)
            imgs.append(img)

        num = len(imgs)
        if num > 100:
            print(f"Too many kernels ({num}) to visualize, showing only the first 100.")
            imgs = imgs[:100]
            num = 100

        cols = int(np.ceil(np.sqrt(num)))
        rows = int(np.ceil(num / cols))

        plt.figure(figsize=(cols * 1.5, rows * 1.5))
        plt.suptitle('Visualization of first conv kernels')

        for i in range(num):
            plt.subplot(rows, cols, i + 1)
            img = imgs[i]
            if img.ndim == 2:
                plt.imshow(img, cmap='gray')
            else:
                plt.imshow(img)
            plt.title(f'Filter {i+1}', fontsize=6)
            plt.axis('off')

        plt.tight_layout()
        if save_path:
            os.makedirs(save_path, exist_ok=True)
            plt.savefig(os.path.join(save_path, 'conv1_kernels.png'))
        plt.close()