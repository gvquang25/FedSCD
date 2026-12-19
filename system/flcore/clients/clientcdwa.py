import time
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from flcore.clients.clientbase import Client
from utils.data_utils import read_client_data
from utils.cdwa_utils import (
    compute_cdwa_client_loss,
    compute_client_distribution_skew,
)


class clientCDWA(Client):
    """
    Client for FedCDWA (Decoupled Federated Prototype Distillation with
    Hierarchical Wasserstein Aggregation):
    - Inherits standard SGD optimizer, data loaders, and evaluation from Client.
    - Splits self.model into feature extractor (self.base) and classifier (self.head).
    - Round 0 (t=1, no global knowledge): trains with cross-entropy only.
    - Round >= 1 (t>=2): trains with CE + decoupled prototype KL distillation
      + first-order prototype L2 alignment + second-order variance alignment.
    - After local training, extracts per-class (mean, var, soft_pred, count)
      and label-distribution skewness in eval() mode.
    """

    def __init__(self, args, id, train_samples, test_samples, **kwargs):
        super().__init__(args, id, train_samples, test_samples, **kwargs)
        seed = getattr(args, 'current_seed', getattr(args, 'seed', 2006))
        torch.manual_seed(seed if seed is not None else 2006)

        self.xi = float(getattr(args, 'cdwa_xi', 0.08))
        self.alpha = float(getattr(args, 'cdwa_alpha', 0.4))
        self.gamma = float(getattr(args, 'cdwa_gamma', 0.2))
        self.tc = float(getattr(args, 'cdwa_tc', 0.7))

        if hasattr(self.model, 'base') and hasattr(self.model, 'head'):
            self.base = self.model.base
            self.head = self.model.head
        elif hasattr(self.model, 'features') and hasattr(self.model, 'classifier'):
            self.base = self.model.features
            self.head = self.model.classifier
        else:
            self.base = self.model
            self.head = nn.Identity()

        self.global_knowledge = {}
        self.has_global_knowledge = False
        self.tensor_cg_protos = None
        self.tensor_cg_vars = None
        self.tensor_cg_softs = None
        self.class_to_cg_idx = torch.full((self.num_classes,), -1, dtype=torch.long, device=self.device)

        self.local_knowledge = {}
        self.local_stats = {}

    def set_knowledge(self, global_knowledge):
        """
        Receives refined global knowledge K = {c: {'mean', 'var', 'soft_pred', 'count'}}
        and caches vectorized tensors on self.device for observed classes C_g.
        """
        self.global_knowledge = global_knowledge if global_knowledge else {}
        obs_classes = sorted(self.global_knowledge.keys())

        if not obs_classes:
            self.has_global_knowledge = False
            self.tensor_cg_protos = None
            self.tensor_cg_vars = None
            self.tensor_cg_softs = None
            self.class_to_cg_idx = torch.full((self.num_classes,), -1, dtype=torch.long, device=self.device)
            return

        proto_list = []
        var_list = []
        soft_list = []
        mapping = torch.full((self.num_classes,), -1, dtype=torch.long, device=self.device)

        for idx, c in enumerate(obs_classes):
            c_int = int(c)
            info = self.global_knowledge[c]
            proto_list.append(info['mean'].detach().to(self.device).float().view(-1))
            var_list.append(info['var'].detach().to(self.device).float().view(-1))
            soft_list.append(info['soft_pred'].detach().to(self.device).float().view(-1))
            if 0 <= c_int < self.num_classes:
                mapping[c_int] = idx

        self.tensor_cg_protos = torch.stack(proto_list, dim=0)
        self.tensor_cg_vars = torch.stack(var_list, dim=0)
        self.tensor_cg_softs = torch.stack(soft_list, dim=0)
        self.class_to_cg_idx = mapping
        self.has_global_knowledge = True

    def train(self):
        trainloader = self.load_train_data()
        self.model.to(self.device)
        self.model.train()

        start_time = time.time()
        max_local_epochs = self.local_epochs
        if self.train_slow:
            max_local_epochs = np.random.randint(1, max(2, max_local_epochs // 2))

        for _ in range(max_local_epochs):
            for x, y in trainloader:
                x = x[0].to(self.device) if isinstance(x, list) else x.to(self.device)
                y = y.to(self.device)

                if self.train_slow:
                    time.sleep(0.1 * np.abs(np.random.rand()))

                rep = self.base(self.augment_train_images(x))
                if rep.dim() > 2:
                    rep = rep.view(rep.size(0), -1)
                logits = self.head(rep)

                if self.has_global_knowledge:
                    loss = compute_cdwa_client_loss(
                        logits=logits,
                        features=rep,
                        labels=y,
                        head_module=self.head,
                        cg_protos=self.tensor_cg_protos,
                        cg_vars=self.tensor_cg_vars,
                        cg_softs=self.tensor_cg_softs,
                        class_to_cg_idx=self.class_to_cg_idx,
                        ce_loss_fn=self.loss,
                        xi=self.xi,
                        alpha=self.alpha,
                        gamma=self.gamma,
                        tc=self.tc,
                    )
                else:
                    loss = self.loss(logits, y)

                if not torch.isfinite(loss):
                    continue

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
                self.optimizer.step()

        if self.learning_rate_decay:
            self.learning_rate_scheduler.step()

        self.extract_local_knowledge()

        self.train_time_cost['num_rounds'] += 1
        self.train_time_cost['total_cost'] += time.time() - start_time

    def extract_local_knowledge(self):
        """
        Extracts per-class prototype mean, element-wise variance (Eq. 23),
        average soft prediction (Eq. 5), sample count, and label skewness (Eq. 15)
        in eval() mode without gradients.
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
        softs_by_class = defaultdict(list)
        class_counts = defaultdict(int)
        total_samples = 0
        tc_safe = max(1e-4, float(self.tc))

        with torch.no_grad():
            for x, y in trainloader:
                x = x[0].to(self.device) if isinstance(x, list) else x.to(self.device)
                y = y.to(self.device)

                rep = self.base(x)
                if rep.dim() > 2:
                    rep = rep.view(rep.size(0), -1)
                logits = self.head(rep)
                soft_probs = F.softmax(logits / tc_safe, dim=-1)

                for idx, yy in enumerate(y):
                    c = int(yy.item())
                    features_by_class[c].append(rep[idx].detach().cpu())
                    softs_by_class[c].append(soft_probs[idx].detach().cpu())
                    class_counts[c] += 1
                    total_samples += 1

        classes_knowledge = {}
        local_stats = {}
        for c, feat_list in features_by_class.items():
            feats = torch.stack(feat_list, dim=0).float()
            softs = torch.stack(softs_by_class[c], dim=0).float()
            count_c = feats.size(0)
            mean_c = feats.mean(dim=0)
            var_c = (feats - mean_c.unsqueeze(0)).pow(2).mean(dim=0)
            std_c = torch.sqrt(torch.clamp(var_c, min=0.0))
            soft_c = softs.mean(dim=0)

            classes_knowledge[c] = {
                'mean': mean_c,
                'var': var_c,
                'soft_pred': soft_c,
                'count': int(count_c),
            }
            local_stats[c] = {
                'mean': mean_c,
                'std': std_c,
                'count': int(count_c),
            }

        _, skew_dist = compute_client_distribution_skew(
            class_counts=class_counts,
            total_samples=total_samples,
            num_classes=self.num_classes,
        )

        self.local_knowledge = {
            'classes': classes_knowledge,
            'class_counts': dict(class_counts),
            'total_samples': int(total_samples),
            'skew_dist': float(skew_dist),
        }
        self.local_stats = local_stats
        return self.local_knowledge
