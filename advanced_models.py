"""Official TabM training and official LimiX in-context regression."""
from importlib.resources import files
from pathlib import Path

import numpy as np


class TabMRegressor:
    def __init__(self, epochs=120, patience=20, k=16, hidden=64, seed=42):
        self.settings = dict(epochs=epochs, patience=patience, k=k, hidden=hidden, seed=seed)

    def build(self, width, device):
        from tabm import TabM

        return TabM.make(
            n_num_features=width, d_out=1, k=self.settings["k"], n_blocks=2,
            d_block=self.settings["hidden"], dropout=0.1,
        ).to(device)

    def fit(self, X, y, validation=None):
        import torch

        torch.manual_seed(self.settings["seed"])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.width = X.shape[1]
        self.mean = float(np.mean(y))
        self.scale = max(float(np.std(y)), 1e-6)
        self.network = self.build(self.width, device)
        optimizer = torch.optim.AdamW(self.network.parameters(), lr=0.002, weight_decay=0.0003)

        def tensors(features, targets):
            x = torch.as_tensor(features, dtype=torch.float32, device=device)
            y_scaled = torch.as_tensor((targets - self.mean) / self.scale, dtype=torch.float32, device=device)
            return x, y_scaled

        x_train, y_train = tensors(X, y)
        if validation is not None:
            x_val, y_val = tensors(*validation)
        best_loss, best_state, stale = float("inf"), None, 0
        for epoch in range(1, self.settings["epochs"] + 1):
            self.network.train()
            for batch in torch.randperm(len(x_train), device=device).split(64):
                optimizer.zero_grad()
                members = self.network(x_train[batch]).squeeze(-1)
                loss = (members - y_train[batch, None]).square().mean()
                loss.backward()
                optimizer.step()
            if validation is None:
                self.best_epoch = epoch
                continue
            self.network.eval()
            with torch.inference_mode():
                val_loss = (self.network(x_val).squeeze(-1).mean(dim=1) - y_val).square().mean().item()
            if val_loss < best_loss - 1e-6:
                best_loss, stale = val_loss, 0
                self.best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in self.network.state_dict().items()}
            else:
                stale += 1
                if stale >= self.settings["patience"]:
                    break
        if validation is not None and best_state is None:
            raise ValueError("TabM produced no finite validation loss")
        if best_state is not None:
            self.network.load_state_dict(best_state)
        self.network.to("cpu").eval()
        return self

    def predict(self, X):
        import torch

        with torch.inference_mode():
            x = torch.as_tensor(X, dtype=torch.float32)
            values = self.network(x).squeeze(-1).mean(dim=1).numpy()
        return values * self.scale + self.mean

    def save(self, path):
        import torch

        torch.save(dict(settings=self.settings, width=self.width, mean=self.mean, scale=self.scale,
                        state=self.network.state_dict()), path)

    @classmethod
    def load(cls, path):
        import torch

        state = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(**state["settings"])
        model.width, model.mean, model.scale = state["width"], state["mean"], state["scale"]
        model.network = model.build(model.width, "cpu").eval()
        model.network.load_state_dict(state["state"])
        return model


class CheckpointUnavailable(RuntimeError):
    """A required official checkpoint or config is missing or differs from the recorded hash."""


class LimiXRegressor:
    def __init__(self, checkpoint, config=None, seed=42, device="cpu"):
        self.checkpoint = Path(checkpoint)
        self.config = config
        self.seed = seed
        self.device = device
        self.predictor = None

    def setup(self):
        import hashlib
        import json

        import torch
        from limix_runtime import CHECKPOINT_SHA256, SOURCE, predictor_for_2m

        legacy = self.checkpoint.stat().st_size == 9558253 and (
            hashlib.sha256(self.checkpoint.read_bytes()).hexdigest() == CHECKPOINT_SHA256
        )
        if legacy:
            predictor = predictor_for_2m()
            default_config = SOURCE / "config/reg_default_noretrieval.json"
        else:
            from ldm_limix import LimiXPredictor

            predictor = LimiXPredictor
            default_config = files("ldm_limix.config").joinpath("reg_default_noretrieval.json")
        if self.config is None:
            self.config = json.loads(default_config.read_text(encoding="utf8"))
        self.predictor = predictor(
            device=torch.device(self.device), model_path=str(self.checkpoint),
            inference_config=self.config, mix_precision=self.device == "cuda", seed=self.seed,
        )

    def fit(self, X, y):
        if not self.checkpoint.is_file():
            raise CheckpointUnavailable(f"Official LimiX checkpoint unavailable at {self.checkpoint}")
        self.context = np.asarray(X, dtype=np.float32)
        self.mean = float(np.mean(y))
        self.scale = max(float(np.std(y)), 1e-6)
        self.targets = np.asarray((y - self.mean) / self.scale, dtype=np.float32)
        self.setup()
        return self

    def predict(self, X):
        # The official predictor prepares context and query together. Send one
        # query at a time so other held-out experiments cannot affect its result.
        estimates = []
        for query in np.asarray(X, dtype=np.float32):
            result = self.predictor.predict(
                self.context, self.targets, query[None, :], task_type="Regression",
            )
            if hasattr(result, "detach"):
                result = result.detach().cpu().numpy()
            estimates.append(float(np.asarray(result).reshape(-1)[0]))
        return np.asarray(estimates) * self.scale + self.mean

    def save(self, path):
        np.savez_compressed(path, context=self.context, targets=self.targets,
                            mean=self.mean, scale=self.scale)

    @classmethod
    def load(cls, path, checkpoint, config, seed, device="cpu"):
        model = cls(checkpoint, config, seed, device)
        with np.load(path, allow_pickle=False) as data:
            model.context = data["context"]
            model.targets = data["targets"]
            model.mean = float(data["mean"].item())
            model.scale = float(data["scale"].item())
        model.setup()
        return model
