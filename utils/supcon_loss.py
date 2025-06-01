import torch
import torch.nn.functional as F

def supervised_contrastive_loss(features, labels=None, temperature=0.07):
    """
    Supervised Contrastive Loss (SupCon, NeurIPS 2020).
    - features: [batch, feat_dim]
    - labels: [batch,] (int)
    """
    device = features.device
    batch_size = features.shape[0]
    features = F.normalize(features, dim=1)
    sim_matrix = torch.div(torch.matmul(features, features.T), temperature)
    sim_matrix = sim_matrix - torch.max(sim_matrix, dim=1, keepdim=True)[0]  # For stability

    mask = torch.eye(batch_size, dtype=torch.bool).to(device)
    if labels is not None:
        labels = labels.contiguous().view(-1, 1)
        pos_mask = torch.eq(labels, labels.T).float().to(device)
        pos_mask = pos_mask * (~mask)
    else:
        pos_mask = (~mask).float()

    exp_sim = torch.exp(sim_matrix) * (~mask)
    log_prob = sim_matrix - torch.log(exp_sim.sum(1, keepdim=True) + 1e-8)

    mean_log_prob_pos = (pos_mask * log_prob).sum(1) / (pos_mask.sum(1) + 1e-8)
    loss = -mean_log_prob_pos.mean()
    return loss
