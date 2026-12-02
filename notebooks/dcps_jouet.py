"""04 — DCPS sur le jouet 2D, comparé au vrai posterior (10 répétitions, boxplots).

Papier : Janati et al. (2024), Algorithme 1 et Annexe A.2. Le code est réécrit en numpy à partir du papier.
Deux détails de l'Algorithme 1 (le Langevin « apprivoisé » et le pas de gradient normalisé) ont été vérifiés dans
le code officiel (https://github.com/Badr-MOUFAD/dcps, src/posterior_samplers/dcps.py), sans en reprendre de ligne.

Ce fichier ne dépend d'aucun autre fichier du projet. Le problème jouet est recopié du notebook 01, avec les mêmes
graines : les mêmes A, x*, y et le même vrai posterior.

Utilisation :
    python notebooks/dcps_jouet.py      ->  resultats/04_dcps_jouet.csv et resultats/04_dcps_jouet.png

Pour comparer une autre méthode (DPS, ...) avec le même problème, la même métrique et les mêmes graines :
    from dcps_jouet import evaluer
    sw = evaluer(ma_methode)      # ma_methode(N, y, sigma_y, rng) -> tableau (N, 2)
"""
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

# ===================================================================== 1. Le problème jouet (notebook 01)
d = 2
grille = np.array([-2, -1, 0, 1, 2])
means = 8.0 * np.array([(a, b) for a in grille for b in grille])    # 25 moyennes m_i, tableau (25, 2)
K = len(means)
weights = np.random.default_rng(0).dirichlet(np.ones(K))             # poids w_i

n = 1000                                                             # nombre d'étapes de diffusion
betas = np.linspace(1e-4, 0.02, n)
alphas = np.concatenate([[1.0], np.cumprod(1 - betas)])              # alphas[k], k = 0, ..., n

rng_pb = np.random.default_rng(10)
d_y = 1
A = rng_pb.standard_normal((d_y, d))                                 # matrice d'observation (1 x 2)
x_star = means[rng_pb.choice(K, p=weights)] + rng_pb.standard_normal(d)   # la vraie valeur inconnue x*
eps_y = rng_pb.standard_normal(d_y)


def observation(sigma_y):
    """y = A x* + sigma_y * eps (pour sigma_y = 1, c'est le y du notebook 01)."""
    return A @ x_star + sigma_y * eps_y


def sample_posterior(N, y, sigma_y, rng):
    """N tirages du vrai posterior : c'est encore un mélange gaussien (notebook 01, section 4)."""
    Sigma = np.linalg.inv(np.eye(d) + A.T @ A / sigma_y**2)
    post_means = (Sigma @ (A.T @ y[:, None] / sigma_y**2 + means.T)).T
    resid = y[None, :] - means @ A.T
    S = sigma_y**2 * np.eye(d_y) + A @ A.T
    log_w = np.log(weights) - 0.5 * np.einsum("ki,ij,kj->k", resid, np.linalg.inv(S), resid)
    comp = rng.choice(K, size=N, p=np.exp(log_w - logsumexp(log_w)))
    return post_means[comp] + rng.standard_normal((N, d)) @ np.linalg.cholesky(Sigma).T


# ===================================================================== 2. Les briques de la diffusion
mm = (means[:, :, None] * means[:, None, :]).reshape(K, d * d)       # les m_i m_i^T, aplatis : (25, 4)


def denoiser(x, k):
    """Débruiteur exact x0_hat = E[X_0 | X_k = x] et sa jacobienne (N, 2, 2).

    x0_hat(x) = sqrt(a) x + (1 - a) sum_i r_i(x) m_i (notebook 01). En dérivant les responsabilités r_i :
    jacobienne = sqrt(a) (I + (1 - a) Cov_r(m)), où Cov_r(m) est la covariance des m_i sous les poids r_i(x).
    On a besoin de cette jacobienne parce que, sans différentiation automatique, les gradients se calculent à la main.
    """
    a = alphas[k]
    log_r = np.log(weights) + np.sqrt(a) * x @ means.T - 0.5 * a * (means**2).sum(axis=1)
    r = np.exp(log_r - log_r.max(axis=1, keepdims=True))            # on soustrait le max pour éviter exp(-1000) = 0
    r /= r.sum(axis=1, keepdims=True)                                # responsabilités r_i(x), (N, K)
    m_bar = r @ means
    cov = (r @ mm).reshape(-1, d, d) - m_bar[:, :, None] * m_bar[:, None, :]
    return np.sqrt(a) * x + (1 - a) * m_bar, np.sqrt(a) * (np.eye(d) + (1 - a) * cov)


def pont(j, k):
    """Loi de X_j sachant X_0 = x0 et X_k = xk (j <= k) : N(c0 x0 + c1 xk, var I). Éq. (A.2)-(A.3)."""
    aj, ak = alphas[j], alphas[k]
    c0 = np.sqrt(aj) * (1 - ak / aj) / (1 - ak)
    c1 = np.sqrt(ak / aj) * (1 - aj) / (1 - ak)
    return c0, c1, (1 - aj) * (1 - ak / aj) / (1 - ak)


def grad_log_g_hat(x, m, k_l, y, sigma_y):
    """Gradient en x de log g_hat_{m,l}(x), le potentiel du bloc l vu depuis X_m = x (éq. 3.6 et A.7).

    - Potentiel intermédiaire (éq. 3.10) : g_l(z) = N(sqrt(alpha_{k_l}) y ; A z, sigma_y^2 I).
      Pour k_l = 0, c'est la vraie vraisemblance g_0.
    - g_hat_{m,l}(x) = E[g_l(X_{k_l})] quand X_{k_l} suit le pont N(mu(x), var I) entre x0_hat(x) et x.
      Comme g_l est gaussien, c'est explicite : N(sqrt(alpha_{k_l}) y ; A mu(x), sigma_y^2 I + var A A^T).
    Renvoie aussi x0_hat(x), qui sert au score dans Langevin.
    """
    x0, jac = denoiser(x, m)
    c0, c1, var = pont(k_l, m)
    mu = c0 * x0 + c1 * x                                            # moyenne du pont, (N, 2)
    S = sigma_y**2 * np.eye(d_y) + var * A @ A.T
    v = (np.sqrt(alphas[k_l]) * y - mu @ A.T) @ np.linalg.inv(S) @ A    # gradient par rapport à mu, (N, 2)
    dmu = c0 * jac + c1 * np.eye(d)                                  # jacobienne de mu(x) (symétrique)
    return np.einsum("nij,nj->ni", dmu, v), x0


# ===================================================================== 3. DCPS (Algorithme 1)
def dcps(N, y, sigma_y, rng, L=3, M=50, n_grad=2, gamma=1e-2, zeta=1.0):
    """N tirages approchés du posterior par DCPS. Paramètres par défaut : ceux du papier pour le jouet (Annexe C).

    L : nombre de blocs ; M : pas de Langevin entre deux blocs ; n_grad : pas de gradient par transition
    (noté K dans le papier) ; gamma : pas de Langevin ; zeta : pas du gradient normalisé.
    Chaque tirage est indépendant des autres : pas de particules, pas de poids.
    """
    ks = np.linspace(0, n, L + 1).round().astype(int)               # 0 = k_0 < k_1 < ... < k_L = n
    x = rng.standard_normal((N, d))                                  # X_{k_L} ~ N(0, I)
    for l in range(L - 1, -1, -1):
        k_l, k_next = ks[l], ks[l + 1]

        # Étape 1 : Langevin « apprivoisé » (éq. A.5-A.6), qui vise pi_{k_next} prop. à g_hat_{k_next,l} p_{k_next}.
        # Le score de p_k est donné par le débruiteur (formule de Tweedie) : (sqrt(a_k) x0_hat - x) / (1 - a_k).
        for _ in range(M):
            g, x0 = grad_log_g_hat(x, k_next, k_l, y, sigma_y)
            g += (np.sqrt(alphas[k_next]) * x0 - x) / (1 - alphas[k_next])
            pas = gamma / (1 + gamma * np.linalg.norm(g, axis=1, keepdims=True))   # le gradient est « apprivoisé »
            x = x + pas * g + np.sqrt(2 * gamma) * rng.standard_normal(x.shape)

        # Étape 2 : on descend le bloc. La transition visée est prop. à g_hat_{j,l}(x_j) p_{j|j+1}(x_j | x_{j+1}).
        # On l'approche par N(mu, diag(exp(rho))) en minimisant le critère variationnel (éq. 3.8).
        for j in range(k_next - 1, k_l - 1, -1):
            x0, _ = denoiser(x, j + 1)
            if j == 0:                                               # dernière transition DDPM : X_0 = x0_hat(X_1)
                x = x0
                break
            c0, c1, var_p = pont(j, j + 1)
            mu_p = c0 * x0 + c1 * x                                  # transition DDPM p_{j|j+1} = N(mu_p, var_p I)
            mu, rho = mu_p.copy(), np.full_like(x, np.log(var_p))    # initialisation : la transition DDPM
            for _ in range(n_grad):
                z = rng.standard_normal(x.shape)
                xj = mu + np.exp(rho / 2) * z                        # un tirage (astuce de reparamétrisation)
                g, _ = grad_log_g_hat(xj, j, k_l, y, sigma_y)
                # Critère (3.8) : -log g_hat(xj) + ||mu - mu_p||^2 / (2 var_p) - 1/2 sum(rho - exp(rho) / var_p)
                grad_mu = -g + (mu - mu_p) / var_p
                grad_rho = -g * np.exp(rho / 2) * z / 2 - 0.5 * (1 - np.exp(rho) / var_p)
                # Pas de gradient normalisé : (mu, rho) avance d'une longueur zeta (Algorithme 1).
                # Le code officiel normalise mu et rho séparément ; ici on suit le papier.
                norme = np.linalg.norm(np.hstack([grad_mu, grad_rho]), axis=1, keepdims=True)
                mu, rho = mu - zeta * grad_mu / norme, rho - zeta * grad_rho / norme
            x = mu + np.exp(rho / 2) * rng.standard_normal(x.shape)
    return x


# ===================================================================== 4. Mesurer l'erreur, avec répétitions
def sliced_wasserstein(x, z, n_dir=100):
    """Distance de Wasserstein « tranchée » (Annexe C.2) entre deux nuages de même taille.

    On projette les deux nuages sur n_dir directions. En 1D, la distance W1 entre deux nuages de même taille
    est l'écart moyen entre les points triés. On fait la moyenne sur les directions.
    """
    theta = np.linspace(0, np.pi, n_dir, endpoint=False)
    u = np.stack([np.cos(theta), np.sin(theta)])                    # directions, (2, n_dir)
    return np.abs(np.sort(x @ u, axis=0) - np.sort(z @ u, axis=0)).mean()


def evaluer(sampler, sigma_y=1.0, R=10, N=2000):
    """Lance R fois sampler(N, y, sigma_y, rng) et renvoie les R distances au vrai posterior.

    La graine de la répétition r est r : deux méthodes évaluées ainsi voient les mêmes graines.
    """
    y = observation(sigma_y)
    sw = []
    for r in range(R):
        rng = np.random.default_rng(r)
        x = sampler(N, y, sigma_y, rng)
        sw.append(sliced_wasserstein(x, sample_posterior(N, y, sigma_y, rng)))
    return np.array(sw)


# ===================================================================== 5. L'expérience : 10 répétitions, boxplots
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    BLEU, ORANGE = "#2a78d6", "#eb6834"          # bleu = vrai posterior, orange = DCPS (couleurs du notebook 01)
    R = 10
    sigmas = [1.0, 0.1]                          # sigma_y = 1 : le problème du notebook 01 ; 0.1 : observation précise
    methodes = {                                 # nom -> sampler(N, y, sigma_y, rng), comme attendu par evaluer
        "plancher": sample_posterior,            # vrai posterior contre vrai posterior : le bruit de la mesure SW
        "DCPS M=50": lambda N, y, s, rng: dcps(N, y, s, rng, M=50),
        "DCPS M=500": lambda N, y, s, rng: dcps(N, y, s, rng, M=500),
    }

    res = {}
    for s in sigmas:
        for nom, sampler in methodes.items():
            res[nom, s] = evaluer(sampler, s, R)
            print(f"sigma_y = {s:<4} {nom:<11} SW médiane = {np.median(res[nom, s]):.3f}  "
                  f"(min {res[nom, s].min():.3f}, max {res[nom, s].max():.3f})")

    dossier = Path(__file__).resolve().parent.parent / "resultats"
    dossier.mkdir(exist_ok=True)
    with open(dossier / "04_dcps_jouet.csv", "w", encoding="utf-8") as f:   # un fichier facile à fusionner
        f.write("methode,sigma_y,repetition,sliced_wasserstein\n")
        for (nom, s), sw in res.items():
            for r, v in enumerate(sw):
                f.write(f"{nom},{s},{r},{v:.4f}\n")

    # Figure : à gauche, une répétition (sigma_y = 1) ; à droite, les 10 répétitions pour chaque sigma_y
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 1 + len(sigmas), figsize=(14, 4.4), gridspec_kw={"width_ratios": [1.3, 1, 1]})
    y, rng = observation(1.0), np.random.default_rng(0)
    x_dcps = dcps(2000, y, 1.0, rng, M=500)
    x_vrai = sample_posterior(2000, y, 1.0, rng)
    ax = axes[0]
    ax.scatter(*x_dcps.T, s=3, color=ORANGE, alpha=0.5, label="DCPS, M = 500")
    ax.scatter(*x_vrai.T, s=3, color=BLEU, alpha=0.5, label="vrai posterior")   # par-dessus : l'orange visible = erreur
    t = np.linspace(-22, 22, 2)
    ax.plot(t, (y[0] - A[0, 0] * t) / A[0, 1], color="black", lw=1, ls="--", label="droite $Ax = y$")
    ax.set_xlim(-22, 22); ax.set_ylim(-22, 22); ax.set_aspect("equal")
    ax.set_title(r"Une répétition ($\sigma_y$ = 1)"); ax.legend(fontsize=8, markerscale=4, loc="lower left")

    jitter = np.random.default_rng(1)
    for ax, s in zip(axes[1:], sigmas):
        ax.boxplot([res[nom, s] for nom in methodes], tick_labels=list(methodes), widths=0.5, showfliers=False,
                   medianprops=dict(color="black", lw=1.5))                # les points sont tracés juste après
        for i, nom in enumerate(methodes, start=1):
            ax.scatter(i + jitter.uniform(-0.08, 0.08, R), res[nom, s], s=16, zorder=3,
                       color=BLEU if nom == "plancher" else ORANGE)
        ax.set_title(rf"$\sigma_y$ = {s} ({R} répétitions)")
        ax.set_ylabel("distance au vrai posterior (sliced Wasserstein)")
    haut = max(ax.get_ylim()[1] for ax in axes[1:])
    for ax in axes[1:]:
        ax.set_ylim(0, haut)                                 # même échelle pour comparer les deux sigma_y
    fig.suptitle(r"DCPS sur le jouet 2D (L = 3, K = 2, $\zeta$ = 1, $\gamma$ = 0,01 ; N = 2000 tirages)")
    fig.tight_layout()
    fig.savefig(dossier / "04_dcps_jouet.png", dpi=130)
    print("résultats écrits dans", dossier)
