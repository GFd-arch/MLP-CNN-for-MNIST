from abc import abstractmethod
import numpy as np


class Optimizer:
    def __init__(self, init_lr, model) -> None:
        self.init_lr = init_lr
        self.model = model

    @abstractmethod
    def step(self):
        pass


class SGD(Optimizer):
    def __init__(self, init_lr, model):
        super().__init__(init_lr, model)
    
    def step(self):
        for layer in self.model.layers:
            if layer.optimizable:
                # weight decay only on W
                if layer.weight_decay:
                    layer.params['W'] *= (1 - self.init_lr * layer.weight_decay_lambda)

                # in-place update
                layer.params['W'] -= self.init_lr * layer.grads['W']
                layer.params['b'] -= self.init_lr * layer.grads['b']


class MomentGD(Optimizer):
    def __init__(self, init_lr, model, momentum=0.9):
        super().__init__(init_lr, model)
        self.mu = momentum
        # initialize velocity
        for layer in self.model.layers:
            if layer.optimizable:
                layer.velocity = {}
                layer.velocity['W'] = np.zeros_like(layer.params['W'])
                layer.velocity['b'] = np.zeros_like(layer.params['b'])

    def step(self):
        for layer in self.model.layers:
            if layer.optimizable:
                # weight decay
                if layer.weight_decay:
                    layer.params['W'] *= (1 - self.init_lr * layer.weight_decay_lambda)
                # Momentum
                layer.velocity['W'] = self.mu * layer.velocity['W'] + layer.grads['W']
                layer.velocity['b'] = self.mu * layer.velocity['b'] + layer.grads['b']
                # update
                layer.params['W'] -= self.init_lr * layer.velocity['W']
                layer.params['b'] -= self.init_lr * layer.velocity['b']