from abc import abstractmethod
import numpy as np

class scheduler():
    def __init__(self, optimizer) -> None:
        self.optimizer = optimizer
        self.step_count = 0
    
    @abstractmethod
    def step():
        pass


class StepLR(scheduler):
    def __init__(self, optimizer, step_size=30, gamma=0.1) -> None:
        super().__init__(optimizer)
        self.optimizer = optimizer
        self.step_count = 0
        self.step_size = step_size
        self.gamma = gamma

    def step(self) -> None:
        self.step_count += 1
        if self.step_count >= self.step_size:
            self.optimizer.init_lr *= self.gamma
            self.step_count = 0


class MultiStepLR(scheduler):
    def __init__(self, optimizer, milestones, gamma):
        super().__init__(optimizer)
        self.optimizer = optimizer
        self.step_count = 0
        self.milestones = milestones
        self.gamma = gamma

    def step(self):
        self.step_count += 1
        if self.step_count in self.milestones:
            self.optimizer.init_lr *= self.gamma
        if self.step_count in self.milestones:
            self.optimizer.init_lr *= self.gamma  


class ExponentialLR(scheduler):
    def __init__(self, optimizer, gamma=0.95):
        super().__init__(optimizer) 
        self.optimizer = optimizer
        self.step_count = 0
        self.gamma = gamma

    def step(self):
        self.step_count += 1
        self.optimizer.init_lr *= self.gamma


class CosineLR(scheduler):
    def __init__(self, optimizer, T_max=10, eta_min=0):
        super().__init__(optimizer)
        self.optimizer = optimizer
        self.step_count = 0
        self.T_max = T_max
        self.eta_min = eta_min

    def step(self):
        self.step_count += 1
        self.optimizer.init_lr = self.eta_min + (self.optimizer.init_lr - self.eta_min) * (1 + np.cos(np.pi * self.step_count / self.T_max)) / 2
        
