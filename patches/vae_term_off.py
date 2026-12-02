"""Ablation (report, Table II, last row): the VAE reward term is multiplied by 0. It is added equally to both actions."""
def patch(src):
    a = "        vae_penalty = dynamic_coef * reconstruction_error\n"
    assert src.count(a) == 1, src.count(a)
    return src.replace(a, "        vae_penalty = 0.0 * dynamic_coef * reconstruction_error   # ablation: no VAE term\n")
