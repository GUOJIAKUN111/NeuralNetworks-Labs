"""Оптимизация координат в полном пакете: у Q единый знаменатель."""
import torch


class Wrapper:
    def __init__(self, model, cuda=False, epochs=750, lr=1.0):
        self.device = torch.device("cuda" if cuda else "cpu")
        self.model = model.to(self.device)
        self.epochs = epochs
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

    def fit(self, pij, i=None, j=None):
        self.model.train()
        args = [torch.as_tensor(pij, device=self.device, dtype=torch.float64)]
        if i is not None:
            args.extend(torch.as_tensor(idx, device=self.device, dtype=torch.long)
                        for idx in (i, j))
        history = []
        for step in range(self.epochs):
            self.optimizer.zero_grad(set_to_none=True)
            loss = self.model(*args)
            history.append(loss.detach())
            loss.backward()
            self.optimizer.step()
            # Убираем общий сдвиг, не меняя расстояния между точками.
            with torch.no_grad():
                y = self.model.logits.weight
                y.sub_(y.mean(0))
        with torch.no_grad():
            history.append(self.model(*args))
        history = torch.stack(history).cpu().numpy()
        if not torch.isfinite(torch.from_numpy(history)).all():
            raise FloatingPointError("Nonfinite KL")
        return history
