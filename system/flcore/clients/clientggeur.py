import time
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from flcore.clients.clientbase import Client
from utils.data_utils import read_client_data
from utils.ggeur_utils import (
    compute_local_class_moments,
    sample_ggeur_features,
)


class clientGGEUR(Client):
    """
    Client for GGEUR (Geometric Knowledge-Guided Localized Global Distribution Alignment):
    - Inherits standard SGD optimizer, data loaders, and evaluation from Client.
    - Splits self.model into feature extractor (self.base) and classifier (self.head).
    - Round 0 (no global geometry): trains with real-data cross-entropy only.
    - Round >= 1: trains with real-data CE + geometry-guided feature augmentation CE
      using global class means and covariance square-root factors.
    - After local training, extracts per-class (mean, full covariance, count)
      in eval() mode without gradients.
    """

    def __init__(self, args, id, train_samples, test_samples, **kwargs):
        super().__init__(args, id, train_samples, test_samples, **kwargs)
        seed = getattr(args, 'current_seed', getattr(args, 'seed', 2006))
        torch.manual_seed(seed if seed is not None else 2006)

        self.noise_scale = float(getattr(args, 'ggeur_noise_scale', 1.0))
        self.aug_weight = float(getattr(args, 'ggeur_aug_weight', 0.5))
        self.num_global_aug = int(getattr(args, 'ggeur_num_global_aug', 1))
        self.use_local_aug = bool(int(getattr(args, 'ggeur_local_aug', 1)))
        self.max_aug_classes = int(getattr(args, 'ggeur_max_aug_classes', 32))

        if hasattr(self.model, 'base') and hasattr(self.model, 'head'):
            self.base = self.model.base
            self.head = self.model.head
        elif hasattr(self.model, 'features') and hasattr(self.model, 'classifier'):
            self.base = self.model.features
            self.head = self.model.classifier
        else:
            self.base = self.model
            self.head = nn.Identity()

        if hasattr(self.head, 'in_features'):
            self.feature_dim = int(self.head.in_features)
        else:
            self.feature_dim = int(getattr(args, 'feature_dim', 512))

        self.global_geometry = {}
        self.local_moments = {}
        self.local_stats = {}

    def set_geometry(self, global_geometry):
        """
        Stores reference to CPU-resident global class geometry:
        {c: {'mean': Tensor[d], 'factor': Tensor[d, d], 'count': int}}.
        """
        self.global_geometry = global_geometry if global_geometry else {}

    def _prepare_device_geometry(self):
        obs_classes = sorted(self.global_geometry.keys())
        if not obs_classes or self.aug_weight <= 0.0:
            return None, None, None, None

        class_ids = []
        means = []
        factors = []
        mapping = torch.full((self.num_classes,), -1, dtype=torch.long, device=self.device)

        for idx, c in enumerate(obs_classes):
            c_int = int(c)
            info = self.global_geometry[c]
            class_ids.append(c_int)
            means.append(info['mean'].detach().float().view(-1))
            factors.append(info['factor'].detach().float())
            if 0 <= c_int < self.num_classes:
                mapping[c_int] = idx

        geo_class_ids = torch.tensor(class_ids, dtype=torch.long, device=self.device)
        geo_means = torch.stack(means, dim=0).to(self.device)
        geo_factors = torch.stack(factors, dim=0).to(self.device)
        return geo_class_ids, geo_means, geo_factors, mapping

    def train(self):
        trainloader = self.load_train_data()
        self.model.to(self.device)
        self.model.train()

        start_time = time.time()
        max_local_epochs = self.local_epochs
        if self.train_slow:
            max_local_epochs = np.random.randint(1, max(2, max_local_epochs // 2))

        geo_class_ids, geo_means, geo_factors, mapping = self._prepare_device_geometry()
        has_geo = geo_means is not None and geo_means.size(0) > 0

        try:
            for _ in range(max_local_epochs):
                for x, y in trainloader:
                    x = x[0].to(self.device) if isinstance(x, list) else x.to(self.device)
                    y = y.to(self.device)

                    if self.train_slow:
                        time.sleep(0.1 * np.abs(np.random.rand()))

                    rep = self.base(self.augment_train_images(x))
                    if rep.dim() > 2:
                        rep = rep.view(rep.size(0), -1)

                    logits_real = self.head(rep)
                    loss = self.loss(logits_real, y)

                    if has_geo:
                        z_aug, y_aug = sample_ggeur_features(
                            real_features=rep,
                            real_labels=y,
                            geo_class_ids=geo_class_ids,
                            geo_means=geo_means,
                            geo_factors=geo_factors,
                            class_to_geo_idx=mapping,
                            noise_scale=self.noise_scale,
                            use_local_aug=self.use_local_aug,
                            num_global_aug=self.num_global_aug,
                            max_aug_classes=self.max_aug_classes,
                        )
                        if z_aug is not None and z_aug.size(0) > 0:
                            logits_aug = self.head(z_aug)
                            loss = loss + self.aug_weight * self.loss(logits_aug, y_aug)

                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()
        finally:
            del geo_class_ids, geo_means, geo_factors, mapping

        if self.learning_rate_decay:
            self.learning_rate_scheduler.step()

        self.extract_local_moments()

        self.train_time_cost['num_rounds'] += 1
        self.train_time_cost['total_cost'] += time.time() - start_time

    def extract_local_moments(self):
        """
        Extracts per-class empirical mean, full covariance matrix, and sample count
        from local training embeddings in eval() mode without gradients.
        """
        trainloader = self.load_train_data()
        if len(trainloader) == 0:
            train_data = read_client_data(
                self.dataset,
                self.id,
                self.args.noniid,
                self.args.balance,
                self.args.alpha_dirich,
                is_train=True,
                num_clients=self.num_clients,
            )
            trainloader = DataLoader(train_data, batch_size=max(1, len(train_data)), drop_last=False, shuffle=False)

        self.model.to(self.device)
        self.model.eval()

        features_by_class = defaultdict(list)
        feat_dim = self.feature_dim

        with torch.no_grad():
            for x, y in trainloader:
                x = x[0].to(self.device) if isinstance(x, list) else x.to(self.device)
                rep = self.base(x)
                if rep.dim() > 2:
                    rep = rep.view(rep.size(0), -1)
                if rep.size(0) > 0:
                    feat_dim = rep.size(1)

                rep_cpu = rep.detach().cpu()
                y_cpu = y.detach().cpu()
                for idx in range(y_cpu.size(0)):
                    c = int(y_cpu[idx].item())
                    features_by_class[c].append(rep_cpu[idx])

        self.local_moments, self.local_stats = compute_local_class_moments(
            features_by_class=features_by_class,
            feat_dim=feat_dim,
        )
        return self.local_moments
