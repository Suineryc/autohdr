import torch


class EMA:
    def __init__(self, model, decay: float = 0.999):
        self.decay = decay
        self.shadow = {}
        self.collected = {}
        self.register(model)

    def register(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.detach().clone()

    def update(self, model):
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            assert name in self.shadow
            new_average = (1.0 - self.decay) * param.detach() + self.decay * self.shadow[name]
            self.shadow[name] = new_average.clone()

    def apply_shadow(self, model):
        self.collected = {}
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            self.collected[name] = param.data.clone()
            param.data = self.shadow[name].clone()

    def restore(self, model):
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            param.data = self.collected[name]
        self.collected = {}



