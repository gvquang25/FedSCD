import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def kl_divergence_probs(p, q, eps=1e-8):
    """
    Computes mean KL(p || q) = (1/M) * sum_m sum_k p[m,k] * log(p[m,k] / q[m,k])
    from probability tensors p and q while preserving gradients cleanly.
    """
    num_classes = p.size(-1)
    denom_shift = 1.0 + num_classes * eps
    p_safe = (p + eps) / denom_shift
    q_safe = (q + eps) / denom_shift
    return torch.sum(p_safe * (torch.log(p_safe) - torch.log(q_safe)), dim=-1).mean()


def compute_client_distribution_skew(class_counts, total_samples, num_classes):
    """
    Computes client label distribution Q_i and L2 distance d_i = ||Q_i - U||_2
    to the uniform class distribution U = [1/K, ..., 1/K] (Eq. 15).
    """
    if num_classes <= 0:
        return [1.0], 0.0
    denom = float(max(1, total_samples))
    uniform = 1.0 / float(num_classes)
    q_dist = []
    dist_sq = 0.0
    for c in range(num_classes):
        qc = float(class_counts.get(c, 0)) / denom
        q_dist.append(qc)
        dist_sq += (qc - uniform) ** 2
    return q_dist, math.sqrt(dist_sq)


def compute_cdwa_client_loss(
    logits,
    features,
    labels,
    head_module,
    cg_protos,
    cg_vars,
    cg_softs,
    class_to_cg_idx,
    ce_loss_fn,
    xi=0.08,
    alpha=0.4,
    gamma=0.2,
    tc=0.7,
):
    """
    Computes the 4-term FedCDWA client local objective (Eq. 25):
      L = L_CE + xi * L_KD + alpha * L_proto + gamma * L_var
    """
    loss_ce = ce_loss_fn(logits, labels)
    total_loss = loss_ce

    if cg_protos is None or cg_protos.size(0) == 0:
        return total_loss

    # 1. Decoupled personalized prototype distillation (Eq. 6 & 7)
    if xi > 0.0 and cg_softs is not None and cg_softs.size(0) == cg_protos.size(0):
        tc_safe = max(1e-4, float(tc))
        z_proto = head_module(cg_protos)
        q_proto = F.softmax(z_proto / tc_safe, dim=-1)
        loss_kd = kl_divergence_probs(q_proto, cg_softs.detach())
        total_loss = total_loss + float(xi) * loss_kd

    # 2. First-order prototype alignment (Eq. 22)
    mapped_idx = class_to_cg_idx[labels]
    valid_mask = mapped_idx >= 0
    if alpha > 0.0 and valid_mask.any():
        target_protos = cg_protos[mapped_idx[valid_mask]].detach()
        loss_proto = F.mse_loss(features[valid_mask], target_protos)
        total_loss = total_loss + float(alpha) * loss_proto

    # 3. Second-order batch-level variance alignment (Eq. 23 & 24)
    if gamma > 0.0 and valid_mask.any() and cg_vars is not None:
        unique_classes = torch.unique(labels[valid_mask])
        var_diffs = []
        for c_tensor in unique_classes:
            c_idx = int(class_to_cg_idx[c_tensor].item())
            if c_idx < 0:
                continue
            c_feats = features[labels == c_tensor]
            if c_feats.size(0) <= 0:
                continue
            c_mean = c_feats.mean(dim=0, keepdim=True)
            c_var = (c_feats - c_mean).pow(2).mean(dim=0)
            target_var = cg_vars[c_idx].detach()
            var_diffs.append(F.mse_loss(c_var, target_var))
        if var_diffs:
            loss_var = torch.stack(var_diffs).mean()
            total_loss = total_loss + float(gamma) * loss_var

    return total_loss


def hwa_intra_class_aggregation(
    local_knowledge_list,
    num_classes,
    zeta=0.4,
    eps=0.2,
    prev_knowledge=None,
):
    """
    Step 1 of HWA: Intra-class Wasserstein Barycenter Aggregation (Eq. 12-16).
    Computes adaptive client weights w_i^c = ReLU(n_i^c - zeta * d_i + eps) / sum(...)
    with sample-proportion fallback if all ReLU weights vanish.
    """
    intra_knowledge = {}

    for c in range(num_classes):
        contributing = []
        for lk in local_knowledge_list:
            if not lk or 'classes' not in lk:
                continue
            c_info = lk['classes'].get(c)
            if c_info is not None and c_info.get('count', 0) > 0:
                contributing.append((
                    c_info['mean'].detach().cpu().float(),
                    c_info['var'].detach().cpu().float(),
                    c_info['soft_pred'].detach().cpu().float(),
                    int(c_info['count']),
                    float(lk.get('skew_dist', 0.0)),
                ))

        if not contributing:
            if prev_knowledge is not None and c in prev_knowledge:
                intra_knowledge[c] = {
                    'mean': prev_knowledge[c]['mean'].clone().detach().cpu(),
                    'var': prev_knowledge[c]['var'].clone().detach().cpu(),
                    'soft_pred': prev_knowledge[c]['soft_pred'].clone().detach().cpu(),
                    'count': int(prev_knowledge[c].get('count', 0)),
                    'observed_in_round': False,
                }
            continue

        total_c = sum(item[3] for item in contributing)
        n_props = [item[3] / float(max(1, total_c)) for item in contributing]
        raw_weights = [
            max(0.0, n_prop - float(zeta) * item[4] + float(eps))
            for n_prop, item in zip(n_props, contributing)
        ]
        weight_sum = sum(raw_weights)
        if weight_sum > 1e-12:
            weights = [w / weight_sum for w in raw_weights]
        else:
            weights = n_props

        feat_dim = contributing[0][0].numel()
        soft_dim = contributing[0][2].numel()
        mu_g = torch.zeros(feat_dim, dtype=torch.float32)
        var_g = torch.zeros(feat_dim, dtype=torch.float32)
        p_g = torch.zeros(soft_dim, dtype=torch.float32)

        for w, (mean_i, var_i, soft_i, _, _) in zip(weights, contributing):
            mu_g += w * mean_i.view(-1)
            var_g += w * var_i.view(-1)
            p_g += w * soft_i.view(-1)

        p_g = p_g / p_g.sum().clamp(min=1e-12)
        intra_knowledge[c] = {
            'mean': mu_g,
            'var': torch.clamp(var_g, min=0.0),
            'soft_pred': p_g,
            'count': int(total_c),
            'observed_in_round': True,
        }

    return intra_knowledge


@torch.no_grad()
def compute_sliced_wasserstein_matrix(proto_matrix, num_projections=256, device='cpu'):
    """
    Computes pairwise Sliced Wasserstein Distance matrix D_SW[c, c'] (Eq. 17)
    across observed class centroids via N_p random unit directions.
    """
    if proto_matrix.size(0) <= 1:
        return torch.zeros((proto_matrix.size(0), proto_matrix.size(0)), device=device, dtype=proto_matrix.dtype)

    feat_dim = proto_matrix.size(1)
    n_proj = max(1, int(num_projections))
    theta = torch.randn(feat_dim, n_proj, device=device, dtype=proto_matrix.dtype)
    theta = F.normalize(theta, p=2, dim=0)

    proj = proto_matrix @ theta  # (M, N_p)
    diff = proj.unsqueeze(1) - proj.unsqueeze(0)  # (M, M, N_p)
    d_sw = torch.sqrt((diff ** 2).mean(dim=-1) + 1e-12)
    return d_sw


@torch.no_grad()
def hwa_inter_class_refinement(intra_knowledge, num_projections=256, ks=5, lam=0.4, device='cpu'):
    """
    Step 2 of HWA: Inter-class Sliced Wasserstein Refinement (Eq. 17-21).
    Blends each observed class's (mean, var, soft_pred) with its top-k_eff SWD neighbors.
    """
    if not intra_knowledge:
        return {}

    obs_classes = sorted(intra_knowledge.keys())
    num_obs = len(obs_classes)
    if num_obs <= 1 or ks <= 0 or lam <= 0.0:
        return copy.deepcopy(intra_knowledge)

    means = torch.stack([intra_knowledge[c]['mean'].float() for c in obs_classes], dim=0).to(device)
    vars_ = torch.stack([intra_knowledge[c]['var'].float() for c in obs_classes], dim=0).to(device)
    softs = torch.stack([intra_knowledge[c]['soft_pred'].float() for c in obs_classes], dim=0).to(device)

    d_sw = compute_sliced_wasserstein_matrix(means, num_projections=num_projections, device=device)
    d_sw.fill_diagonal_(float('inf'))

    k_eff = min(int(ks), num_obs - 1)
    _, nn_indices = torch.topk(d_sw, k=k_eff, dim=-1, largest=False)

    lam_f = float(lam)
    refined_means = (1.0 - lam_f) * means + lam_f * means[nn_indices].mean(dim=1)
    refined_vars = (1.0 - lam_f) * vars_ + lam_f * vars_[nn_indices].mean(dim=1)
    refined_softs = (1.0 - lam_f) * softs + lam_f * softs[nn_indices].mean(dim=1)
    refined_softs = refined_softs / refined_softs.sum(dim=-1, keepdim=True).clamp(min=1e-12)

    refined_knowledge = {}
    for idx, c in enumerate(obs_classes):
        refined_knowledge[c] = {
            'mean': refined_means[idx].detach().cpu(),
            'var': torch.clamp(refined_vars[idx].detach().cpu(), min=0.0),
            'soft_pred': refined_softs[idx].detach().cpu(),
            'count': int(intra_knowledge[c].get('count', 0)),
            'observed_in_round': bool(intra_knowledge[c].get('observed_in_round', True)),
        }

    return refined_knowledge


def server_mutual_distillation(
    global_model,
    refined_knowledge,
    local_knowledge_list,
    ts=0.7,
    eta_s=0.5,
    server_steps=10,
    server_lr=0.015,
    device='cpu',
):
    """
    Step 4 of FedCDWA: Server-side Bidirectional Mutual Distillation (Eq. 8-10).
    Updates the global classifier head over E_s steps using consensus soft predictions
    p_bar^c = (1/|S_c^t|) * sum p_i^c, then refreshes refined_knowledge[c]['soft_pred'].
    """
    if not refined_knowledge or not local_knowledge_list or server_steps <= 0:
        return refined_knowledge

    head = getattr(global_model, 'head', getattr(global_model, 'classifier', None))
    if head is None or isinstance(head, nn.Identity):
        return refined_knowledge
    head_params = [p for p in head.parameters() if p.requires_grad]
    if not head_params:
        return refined_knowledge

    distill_classes = []
    mu_list = []
    p_bar_list = []

    for c in sorted(refined_knowledge.keys()):
        if not refined_knowledge[c].get('observed_in_round', True):
            continue
        soft_preds_c = [
            lk['classes'][c]['soft_pred'].detach().cpu().float().view(-1)
            for lk in local_knowledge_list
            if lk and 'classes' in lk and c in lk['classes'] and lk['classes'][c].get('count', 0) > 0
        ]
        if not soft_preds_c:
            continue
        p_bar_c = torch.stack(soft_preds_c, dim=0).mean(dim=0)
        p_bar_c = p_bar_c / p_bar_c.sum().clamp(min=1e-12)
        distill_classes.append(c)
        mu_list.append(refined_knowledge[c]['mean'].detach().float().view(-1))
        p_bar_list.append(p_bar_c)

    if not distill_classes:
        return refined_knowledge

    global_model.to(device)
    was_training = head.training
    head.train()

    mu_tensor = torch.stack(mu_list, dim=0).to(device)
    p_bar_tensor = torch.stack(p_bar_list, dim=0).to(device)
    ts_safe = max(1e-4, float(ts))
    optimizer = torch.optim.SGD(head_params, lr=float(server_lr))

    for _ in range(int(server_steps)):
        logits_g = head(mu_tensor)
        p_g = F.softmax(logits_g / ts_safe, dim=-1)
        loss_mutual = (
            kl_divergence_probs(p_g, p_bar_tensor)
            + float(eta_s) * kl_divergence_probs(p_bar_tensor, p_g)
        )
        if not torch.isfinite(loss_mutual):
            break
        optimizer.zero_grad()
        loss_mutual.backward()
        torch.nn.utils.clip_grad_norm_(head_params, max_norm=5.0)
        optimizer.step()

    head.eval()
    with torch.no_grad():
        final_p_g = F.softmax(head(mu_tensor) / ts_safe, dim=-1).detach().cpu()

    head.train(was_training)

    for idx, c in enumerate(distill_classes):
        refined_knowledge[c]['soft_pred'] = final_p_g[idx]

    return refined_knowledge
