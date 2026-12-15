import torch
import torch.nn.functional as F


def compute_local_class_moments(features_by_class, feat_dim=512):
    """
    Computes empirical class-wise mean, full covariance matrix (normalized by n_k^c),
    diagonal std, and sample count on CPU from extracted embeddings.
    For singleton classes (n_k^c == 1), covariance is a zero matrix.
    """
    local_moments = {}
    local_stats = {}

    for c, feat_list in features_by_class.items():
        if not feat_list:
            continue
        feats = torch.stack(feat_list, dim=0).float().cpu()
        n_c = feats.size(0)
        d = feats.size(1) if feats.dim() > 1 else feat_dim
        mean_c = feats.mean(dim=0)

        if n_c > 1:
            centered = feats - mean_c.unsqueeze(0)
            cov_c = (centered.t() @ centered) / float(n_c)
        else:
            cov_c = torch.zeros((d, d), dtype=torch.float32)

        std_c = torch.sqrt(torch.clamp(torch.diag(cov_c), min=0.0))

        local_moments[int(c)] = {
            'mean': mean_c,
            'cov': cov_c,
            'count': int(n_c),
        }
        local_stats[int(c)] = {
            'mean': mean_c,
            'std': std_c,
            'count': int(n_c),
        }

    return local_moments, local_stats


def select_guided_clients_for_class(contributing, threshold=1.0):
    """
    Selects top clients sorted descending by class sample count until
    cumulative samples reach threshold * total_class_samples (client-guided_set.py).
    """
    if threshold >= 1.0 or len(contributing) <= 1:
        return contributing

    sorted_items = sorted(contributing, key=lambda item: item[2], reverse=True)
    total_samples = sum(item[2] for item in sorted_items)
    target = float(total_samples) * float(threshold)

    selected = []
    cum = 0
    for item in sorted_items:
        selected.append(item)
        cum += item[2]
        if cum >= target:
            break
    return selected


def aggregate_global_covariances(local_moments_list, num_classes, threshold=1.0):
    """
    Pools per-class means and full covariance matrices across contributing clients
    using the exact Law of Total Covariance:
      mu_g = sum(n_k * mu_k) / N_c
      cov_g = sum(n_k * (cov_k + (mu_k - mu_g)(mu_k - mu_g)^T)) / N_c
    """
    pooled = {}

    for c in range(num_classes):
        contributing = []
        for lm in local_moments_list:
            if not lm or c not in lm:
                continue
            info = lm[c]
            cnt = int(info.get('count', 0))
            if cnt > 0:
                contributing.append((
                    info['mean'].detach().cpu().float().view(-1),
                    info['cov'].detach().cpu().float(),
                    cnt,
                ))

        if not contributing:
            continue

        selected = select_guided_clients_for_class(contributing, threshold=threshold)
        total_n = sum(item[2] for item in selected)
        if total_n <= 0:
            continue

        d = selected[0][0].numel()
        pooled_mean = torch.zeros(d, dtype=torch.float32)
        for mu_k, _, n_k in selected:
            pooled_mean += float(n_k) * mu_k
        pooled_mean /= float(total_n)

        pooled_cov = torch.zeros((d, d), dtype=torch.float32)
        for mu_k, cov_k, n_k in selected:
            diff = (mu_k - pooled_mean).unsqueeze(1)
            pooled_cov += float(n_k) * (cov_k + diff @ diff.t())
        pooled_cov /= float(total_n)

        pooled[c] = {
            'mean': pooled_mean,
            'cov': pooled_cov,
            'count': int(total_n),
        }

    return pooled


@torch.no_grad()
def decompose_class_covariances(
    pooled_moments,
    prev_geometry=None,
    cov_eps=1e-6,
    eig_scale=1.0,
    device='cpu',
):
    """
    Symmetrizes each pooled class covariance matrix, adds diagonal stabilization
    cov_eps * I_d, performs symmetric eigendecomposition torch.linalg.eigh, clamps
    negative eigenvalues to 0, and returns sampling square-root factor
    B_c = V_c * diag(sqrt(eigvals)) on CPU.
    Classes absent in pooled_moments retain prev_geometry if previously observed.
    """
    geometry = {}
    if prev_geometry:
        for c, info in prev_geometry.items():
            geometry[c] = {
                'mean': info['mean'].detach().cpu(),
                'factor': info['factor'].detach().cpu(),
                'count': int(info.get('count', 0)),
            }

    for c in sorted(pooled_moments.keys()):
        mu_c = pooled_moments[c]['mean'].detach().cpu().float()
        cov = pooled_moments[c]['cov'].detach().cpu().float()
        d = cov.size(0)
        cov_sym = 0.5 * (cov + cov.t())

        eigvals, eigvecs = _safe_eigh(cov_sym, cov_eps=cov_eps, device=device)
        eigvals = torch.clamp(eigvals, min=0.0)

        if eig_scale != 1.0 and d > 0:
            top_k = min(10, d)
            scale = torch.linspace(1.0, float(eig_scale), top_k, device=eigvals.device, dtype=eigvals.dtype)
            eigvals = eigvals.clone()
            eigvals[-top_k:] = eigvals[-top_k:] * scale

        sqrt_eig = torch.sqrt(eigvals)
        factor = (eigvecs * sqrt_eig.unsqueeze(0)).detach().cpu().float()

        geometry[c] = {
            'mean': mu_c,
            'factor': factor,
            'count': int(pooled_moments[c].get('count', 0)),
        }

    return geometry


def _safe_eigh(cov_sym, cov_eps=1e-6, device='cpu'):
    """
    Runs torch.linalg.eigh with progressive diagonal jitter and CPU float64 fallback.
    """
    d = cov_sym.size(0)
    eye = torch.eye(d, dtype=cov_sym.dtype, device=device)
    cov_dev = cov_sym.to(device)
    jitter = max(1e-8, float(cov_eps))

    for _ in range(5):
        try:
            return torch.linalg.eigh(cov_dev + jitter * eye)
        except RuntimeError:
            jitter *= 10.0

    cov_cpu64 = cov_sym.to('cpu', dtype=torch.float64)
    eye_cpu64 = torch.eye(d, dtype=torch.float64)
    eigvals, eigvecs = torch.linalg.eigh(cov_cpu64 + jitter * eye_cpu64)
    return eigvals.float(), eigvecs.float()


@torch.no_grad()
def sample_ggeur_features(
    real_features,
    real_labels,
    geo_class_ids,
    geo_means,
    geo_factors,
    class_to_geo_idx,
    noise_scale=1.0,
    use_local_aug=True,
    num_global_aug=1,
    max_aug_classes=32,
):
    """
    Samples geometry-guided augmented features around:
      1) detached local real embeddings (Single-Domain GGEUR), and
      2) global class prototypes (for scarce/missing classes under label skew).
    Returns (z_aug, y_aug) or (None, None) if no geometry is usable.
    """
    if geo_means is None or geo_means.size(0) == 0:
        return None, None

    aug_feats = []
    aug_labels = []
    scale = float(noise_scale)

    # 1. Local-anchor geometry augmentation
    if use_local_aug and real_features is not None and real_features.size(0) > 0:
        mapped = class_to_geo_idx[real_labels]
        valid = mapped >= 0
        if valid.any():
            anchors = real_features.detach()[valid]
            factors = geo_factors[mapped[valid]]
            eps = torch.randn_like(anchors)
            noise = torch.bmm(factors, eps.unsqueeze(-1)).squeeze(-1)
            aug_feats.append(anchors + scale * noise)
            aug_labels.append(real_labels[valid])

    # 2. Global-prototype geometry augmentation
    num_glob = int(num_global_aug)
    if num_glob > 0:
        num_obs = geo_means.size(0)
        if max_aug_classes > 0 and num_obs > int(max_aug_classes):
            chosen = torch.randperm(num_obs, device=geo_means.device)[:int(max_aug_classes)]
        else:
            chosen = torch.arange(num_obs, device=geo_means.device)

        if num_glob > 1:
            chosen = chosen.repeat(num_glob)

        anchors_g = geo_means[chosen]
        factors_g = geo_factors[chosen]
        eps_g = torch.randn_like(anchors_g)
        noise_g = torch.bmm(factors_g, eps_g.unsqueeze(-1)).squeeze(-1)
        aug_feats.append(anchors_g + scale * noise_g)
        aug_labels.append(geo_class_ids[chosen])

    if not aug_feats:
        return None, None

    return torch.cat(aug_feats, dim=0), torch.cat(aug_labels, dim=0)
