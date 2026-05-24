from abc import abstractmethod
import numpy as np

class Layer():
    def __init__(self) -> None:
        self.optimizable = True
    
    @abstractmethod
    def forward():
        pass

    @abstractmethod
    def backward():
        pass


class Linear(Layer):
    """
    The linear layer for a neural network. You need to implement the forward function and the backward function.
    """
    def __init__(self, in_dim, out_dim, weight_decay=False, weight_decay_lambda=1e-8) -> None:
        super().__init__()
        self.W = np.random.randn(in_dim, out_dim) * np.sqrt(2.0 / in_dim)
        self.b = np.zeros((1, out_dim))
        self.grads = {'W' : None, 'b' : None}
        self.input = None # Record the input for backward process.

        self.params = {'W' : self.W, 'b' : self.b}

        self.weight_decay = weight_decay # whether using weight decay
        self.weight_decay_lambda = weight_decay_lambda # control the intensity of weight decay
            
    def __call__(self, X) -> np.ndarray:
        return self.forward(X)

    def forward(self, X):
        """
        input: [batch_size, in_dim]
        out: [batch_size, out_dim]
        """
        # W, b for this layer
        W, b = self.W, self.b
        # Record input
        self.input = X
        # Linear calculation
        return X.dot(W) + b

    def backward(self, grad : np.ndarray):
        """
        input: [batch_size, out_dim] the grad passed by the next layer.
        output: [batch_size, in_dim] the grad to be passed to the previous layer.
        This function also calculates the grads for W and b.
        """
        # Compute gradients for W and b
        self.grads['W'] = self.input.T @ grad
        self.grads['b'] = np.sum(grad, axis=0, keepdims=True)
        
        # Add weight decay
        if self.weight_decay:
            self.grads['W'] += self.weight_decay_lambda * self.W
        
        # Compute gradient to pass to previous layer
        return grad @ self.W.T
    
    def clear_grad(self):
        self.grads = {'W' : None, 'b' : None}


class conv2D(Layer):
    """
    The 2D convolutional layer. Try to implement it on your own.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, initialize_method=np.random.normal, weight_decay=False, weight_decay_lambda=1e-8) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.W = initialize_method(size=(out_channels, in_channels, kernel_size, kernel_size))
        self.b = initialize_method(size=(out_channels,))
        self.grads = {'W': None, 'b': None}
        self.input = None
        self.params = {'W': self.W, 'b': self.b}
        self.weight_decay = weight_decay
        self.weight_decay_lambda = weight_decay_lambda

    def __call__(self, X) -> np.ndarray:
        return self.forward(X)
    
    def forward(self, X):
        """
        input X: [batch, channels, H, W]
        W : [1, out, in, k, k]
        no padding
        """
        self.input = X
        N, C_in, H, W = X.shape

        K = self.kernel_size
        S = self.stride
        P = self.padding
        H_out = (H + 2*P - K) // S + 1
        W_out = (W + 2*P - K) // S + 1

        if P > 0:
            X_padded = np.pad(X, ((0,0),(0,0),(P,P),(P,P)))
        else:
            X_padded = X

        self.X_padded = X_padded
        out = np.zeros((N, self.out_channels, H_out, W_out))

        for n in range(N):
            for oc in range(self.out_channels):
                for i in range(H_out):
                    for j in range(W_out):
                        h = i * S
                        w = j * S
                        patch = X_padded[n, :, h:h+K, w:w+K]
                        out[n, oc, i, j] = np.sum(patch * self.W[oc]) + self.b[oc]
        self.output_shape = out.shape
        return out

    def backward(self, grads):
        """
        grads : [batch_size, out_channel, out_H, out_W]
        """
        if grads.ndim == 2:
            grads = grads.reshape(self.output_shape)

        N, C_out, H_out, W_out = grads.shape
        _, C_in, H, W = self.input.shape

        K = self.kernel_size
        S = self.stride
        P = self.padding
        X_padded = self.X_padded
        dX_padded = np.zeros_like(X_padded)

        dW = np.zeros_like(self.W)
        db = np.sum(grads, axis=(0,2,3))

        for n in range(N):
            for oc in range(C_out):
                for i in range(H_out):
                    for j in range(W_out):
                        h = i * S
                        w = j * S
                        grad_val = grads[n, oc, i, j]
                        patch = X_padded[n, :, h:h+K, w:w+K]
                        # dW
                        dW[oc] += grad_val * patch
                        # dX
                        dX_padded[n, :, h:h+K, w:w+K] += grad_val * self.W[oc]
        # weight decay
        if self.weight_decay:
            dW += self.weight_decay_lambda * self.W

        # remove padding
        if P > 0:
            dX = dX_padded[:, :, P:-P, P:-P]
        else:
            dX = dX_padded

        self.grads['W'] = dW
        self.grads['b'] = db
        return dX
    
    def clear_grad(self):
        self.grads = {'W' : None, 'b' : None}


class ReLU(Layer):
    """
    An activation layer.
    """
    def __init__(self) -> None:
        super().__init__()
        self.input = None
        self.optimizable =False

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        self.input = X
        output = np.where(X<0, 0, X)
        return output
    
    def backward(self, grads):
        assert self.input.shape == grads.shape
        output = np.where(self.input < 0, 0, grads)
        return output


class MultiCrossEntropyLoss(Layer):
    """
    A multi-cross-entropy loss layer, with Softmax layer in it, which could be cancelled by method cancel_softmax
    """
    def __init__(self, model = None, max_classes = 10) -> None:
        super().__init__()
        self.optimizable = False
        self.model = model
        self.max_classes = max_classes
        self.has_softmax = True
        self.input = None
        self.labels = None
        self.grads = None

    def __call__(self, predicts, labels):
        return self.forward(predicts, labels)
    
    def forward(self, predicts, labels):
        """
        predicts: [batch_size, D]
        labels : [batch_size, ]
        This function generates the loss.
        """
        eps = 1e-15
        # Create one-hot labels
        labels_onehot = np.zeros((labels.shape[0], predicts.shape[1]))
        labels_onehot[np.arange(labels.shape[0]), labels] = 1

        self.input = predicts
        self.labels = labels_onehot

        if self.has_softmax:
            probs = softmax(predicts)
            return -np.sum(labels_onehot * np.log(probs + eps)) / labels.shape[0]
        else:
            return -np.sum(labels_onehot * np.log(predicts + eps)) / labels.shape[0]
    
    def backward(self):
        # first compute the grads from the loss to the input
        eps = 1e-15
        if self.has_softmax:
            probs = softmax(self.input)
            self.grads = (probs - self.labels) / self.labels.shape[0]
        else:
            self.grads = - self.labels / (self.input + eps) / self.labels.shape[0]
        # Then send the grads to model for back propagation
        self.model.backward(self.grads)

    def cancel_soft_max(self):
        self.has_softmax = False
        return self
    
    
class L2Regularization(Layer):
    """
    L2 Reg can act as weight decay that can be implemented in class Linear.
    """
    def __init__(self, lambda_=1e-4):
        super().__init__()
        self.optimizable = False
        self.lambda_ = lambda_
        self.input = None

    def forward(self, X):
        self.input = X
        return (self.lambda_ / 2) * np.sum(X ** 2)

    def backward(self, grad):
        return self.lambda_ * self.input * grad
       

def softmax(X):
    x_max = np.max(X, axis=1, keepdims=True)
    x_exp = np.exp(X - x_max)
    partition = np.sum(x_exp, axis=1, keepdims=True)
    return x_exp / partition