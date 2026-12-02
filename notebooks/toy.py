"""
toy.py -- le jouet du papier DCPS (mélange de 25 gaussiennes), en numpy, en dimension d quelconque.

Tout ce dont les notebooks 02 (filtre particulaire), 03 (DPS) et 04 (DCPS) ont besoin, en forme close :
débruiteur exact et sa jacobienne, score, pont gaussien, DDPM, posterior exact, évidence exacte log p(y),
cost-to-go exact g_k^*, approximation DPS de g_k^* et son gradient, distance de Wasserstein tranchée (SW).
Et aussi : l'échantillonneur DCPS (section 6) et de quoi comparer les méthodes entre elles (section 7).

Conventions (celles du papier et du notebook 01) :
  - alphas[k] est l'alpha CUMULÉ (le "alpha barre" du DDPM), alphas[0] = 1, alphas[n] ~ 0 ;
  - X_k = sqrt(alpha_k) X_0 + sqrt(1 - alpha_k) eps ;
  - la plupart des fonctions prennent a = alphas[k] (un réel) plutôt que k : aucune variable globale ;
  - x : tableau (N, d) ; y : (d_y,) ; A : (d_y, d) ; les log-densités sont normalisées (vraies densités) ;
  - un échantillonneur a la signature sampler(N, alphas, prior, pb, rng) -> tableau (N, d).
Avec make_prior(d=2, seed=0) et make_problem(prior, d_y=1, sigma_y=1.0, seed=10), on retrouve exactement
le prior et le problème du notebook 01 (y = -14.61).

Comparer une méthode au vrai posterior (mêmes graines, même métrique pour tout le monde) :
    sw = evaluer(dcps_sample, alphas, prior, pb)      # R = 10 distances SW, une par répétition
Un DPS écrit avec la même signature, dps_sample(N, alphas, prior, pb, rng), se compare de la même façon.

Lancer l'expérience de la partie 04 (DCPS sur le jouet 2D, 10 répétitions, boxplots) :
    python notebooks/toy.py      ->  resultats/04_dcps_jouet.csv et resultats/04_dcps_jouet.png

Source de DCPS : Janati et al. (2024), Algorithme 1 et Annexe A.2, réécrit en numpy à partir du papier. Deux détails
de l'Algorithme 1 (le Langevin « apprivoisé » et le pas de gradient normalisé) ont été vérifiés dans le code officiel
(https://github.com/Badr-MOUFAD/dcps, src/posterior_samplers/dcps.py), sans en reprendre de ligne.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp

LOG_2PI = np.log(2 * np.pi)


# ---------------------------------------------------------------------------------------------
# 0. Densité gaussienne et mélanges
# ---------------------------------------------------------------------------------------------
def log_gauss(z, mu, S):
    """log N(z; mu, S) pour une covariance S (p, p) commune. z et mu : broadcastables, dernier axe = p."""
    p = S.shape[0]
    L = np.linalg.cholesky(S)
    diff = z - mu
    sol = solve_triangular(L, diff.reshape(-1, p).T, lower=True)        # L^{-1} (z - mu), (p, M)
    quad = (sol ** 2).sum(axis=0).reshape(diff.shape[:-1])
    return -0.5 * quad - np.log(np.diag(L)).sum() - 0.5 * p * LOG_2PI


@dataclass
class GaussMixture:
    """Mélange sum_i w_i N(m_i, cov) avec une covariance commune (identité pour le prior).
    On stocke log w_i : des poids a posteriori minuscules (1e-300) restent exacts."""
    log_weights: np.ndarray   # (K,)
    means: np.ndarray         # (K, d)
    cov: np.ndarray           # (d, d)

    @property
    def weights(self):
        return np.exp(self.log_weights)

    @property
    def d(self):
        return self.means.shape[1]

    @property
    def K(self):
        return self.means.shape[0]

    def sample(self, N, rng):
        comp = rng.choice(self.K, size=N, p=self.weights)             # 1) composante i avec proba w_i
        L = np.linalg.cholesky(self.cov)
        return self.means[comp] + rng.standard_normal((N, self.d)) @ L.T   # 2) x = m_i + bruit N(0, cov)

    def logpdf(self, x):
        lp = self.log_weights[None, :] + log_gauss(x[:, None, :], self.means[None, :, :], self.cov)
        return logsumexp(lp, axis=1)


# ---------------------------------------------------------------------------------------------
# 1. Le prior, le planning, le problème inverse
# ---------------------------------------------------------------------------------------------
def make_prior(d=2, seed=0):
    """Mélange de 25 gaussiennes N(m_i, I) ; m_i = 8 (a, b, a, b, ...) avec a, b dans {-2, ..., 2} ;
    poids ~ Dirichlet(1, ..., 1). d doit être pair (d = 2, 10, 100 dans le papier)."""
    assert d % 2 == 0, "d doit être pair"
    rng = np.random.default_rng(seed)
    grille = np.array([-2, -1, 0, 1, 2])
    means = 8.0 * np.array([np.tile([a, b], d // 2) for a in grille for b in grille])
    weights = rng.dirichlet(np.ones(len(means)))
    return GaussMixture(np.log(weights), means, np.eye(d))


def make_alphas(n=1000, beta_min=1e-4, beta_max=0.02):
    """Planning linéaire de Ho et al. (2020) ; renvoie alphas[0..n] (cumulés), alphas[0] = 1."""
    betas = np.linspace(beta_min, beta_max, n)
    return np.concatenate([[1.0], np.cumprod(1 - betas)])


@dataclass
class Problem:
    """Problème inverse linéaire gaussien y = A x* + sigma_y * bruit."""
    A: np.ndarray        # (d_y, d)
    y: np.ndarray        # (d_y,)
    sigma_y: float
    x_star: np.ndarray   # (d,) la vraie valeur (inconnue en pratique, utile pour les figures)


def make_problem(prior, d_y=1, sigma_y=1.0, seed=10):
    """A à coefficients N(0, 1), x* tiré selon le prior, y = A x* + sigma_y eps.
    Dans le papier (Table 1) : d_y = 1 et sigma_y ~ U[0, 1] ; on peut tirer sigma_y à part."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((d_y, prior.d))
    comp = rng.choice(prior.K, p=prior.weights)
    x_star = prior.means[comp] + rng.standard_normal(prior.d)
    y = A @ x_star + sigma_y * rng.standard_normal(d_y)
    return Problem(A, y, float(sigma_y), x_star)


def forward_sample(x0, a, rng):
    """Tire X_k sachant X_0 = x0 : X_k = sqrt(a) x0 + sqrt(1 - a) eps, avec a = alphas[k]."""
    return np.sqrt(a) * x0 + np.sqrt(1 - a) * rng.standard_normal(x0.shape)


# ---------------------------------------------------------------------------------------------
# 2. La loi de X_k, le débruiteur exact et ses dérivées (covariances identité)
#    X_k ~ sum_i w_i N(sqrt(a) m_i, I)        X_0 | X_k = x, composante i ~ N((1-a) m_i + sqrt(a) x, (1-a) I)
# ---------------------------------------------------------------------------------------------
def _log_joint(x, a, prior):
    """log w_i + log N(x; sqrt(a) m_i, I), tableau (N, K). (|x - c|^2 développé : plus rapide en grande dimension.)"""
    m = prior.means
    sq = (x ** 2).sum(1)[:, None] - 2 * np.sqrt(a) * (x @ m.T) + a * (m ** 2).sum(1)[None, :]
    return prior.log_weights[None, :] - 0.5 * sq - 0.5 * prior.d * LOG_2PI


def log_marginal(x, a, prior):
    """log p_k(x), densité de X_k. (N,)"""
    return logsumexp(_log_joint(x, a, prior), axis=1)


def log_responsibilities(x, a, prior):
    """log r_i(x) = log P(composante i | X_k = x), avec r_i(x) ∝ w_i N(x; sqrt(a) m_i, I). (N, K)
    C'est lj - logsumexp(lj), écrit à la main : scipy.special.logsumexp coûte ~5 ms par appel, et cette
    fonction est appelée à chaque pas des échantillonneurs."""
    lj = _log_joint(x, a, prior)
    lj = lj - lj.max(axis=1, keepdims=True)                         # on soustrait le max : pas de exp(-1000) = 0
    return lj - np.log(np.exp(lj).sum(axis=1, keepdims=True))


def denoiser(x, a, prior, r=None):
    """Débruiteur exact x̂_0(x) = E[X_0 | X_k = x] = sqrt(a) x + (1 - a) sum_i r_i(x) m_i. (N, d)
    r (optionnel) : les responsabilités en x si on les a déjà, pour ne pas les recalculer."""
    if r is None:
        r = np.exp(log_responsibilities(x, a, prior))
    return np.sqrt(a) * x + (1 - a) * r @ prior.means


def score(x, a, prior):
    """∇ log p_k(x) = -x + sqrt(a) sum_i r_i(x) m_i  (= (sqrt(a) x̂_0(x) - x) / (1 - a) : Tweedie). (N, d)"""
    r = np.exp(log_responsibilities(x, a, prior))
    return -x + np.sqrt(a) * r @ prior.means


def denoiser_jvp(x, a, prior, v, r=None):
    """J(x) v, où J = ∂x̂_0/∂x = sqrt(a) (I + (1 - a) C(x)) et C(x) = sum_i r_i (m_i - m̄)(m_i - m̄)^T
    (covariance des centres sous les responsabilités, m̄ = sum_i r_i m_i).
    J est symétrique : J^T v = J v, d'où les gradients du type ∇_x f(x̂_0(x)) = J(x) ∇f(x̂_0). (N, d)
    r (optionnel) : les responsabilités en x si on les a déjà, pour ne pas les recalculer."""
    m = prior.means
    if r is None:
        r = np.exp(log_responsibilities(x, a, prior))              # (N, K)
    mbar = r @ m                                                     # (N, d)
    Cv = (r * (v @ m.T)) @ m - mbar * (mbar * v).sum(1, keepdims=True)
    return np.sqrt(a) * (v + (1 - a) * Cv)


def denoiser_jacobian(x, a, prior):
    """La jacobienne complète J(x), tableau (N, d, d). Pour les tests et les petites dimensions."""
    m = prior.means
    r = np.exp(log_responsibilities(x, a, prior))
    mbar = r @ m
    C = np.einsum("nk,ki,kj->nij", r, m, m) - np.einsum("ni,nj->nij", mbar, mbar)
    return np.sqrt(a) * (np.eye(prior.d)[None] + (1 - a) * C)


# ---------------------------------------------------------------------------------------------
# 3. Pont gaussien et DDPM
# ---------------------------------------------------------------------------------------------
def bridge_coefs(aj, ak):
    """Les coefficients du pont : X_j | X_0 = x0, X_k = xk ~ N(c0 x0 + c1 xk, var I) (j <= k, k >= 1).
    Éq. (A.2)-(A.3), aj = alphas[j], ak = alphas[k]. DCPS a besoin de c0 et c1 pour dériver la moyenne."""
    c0 = np.sqrt(aj) * (1 - ak / aj) / (1 - ak)
    c1 = np.sqrt(ak / aj) * (1 - aj) / (1 - ak)
    var = (1 - aj) * (1 - ak / aj) / (1 - ak)
    return c0, c1, var


def bridge_mean_var(x0, xk, aj, ak):
    """Loi de X_j sachant X_0 = x0 et X_k = xk (j < k) : N(mean, var I). Éq. (A.2)-(A.3).
    aj = alphas[j], ak = alphas[k]."""
    c0, c1, var = bridge_coefs(aj, ak)
    return c0 * x0 + c1 * xk, var


def ddpm_mean_var(x_next, k, alphas, prior):
    """Moyenne et variance de la transition DDPM p_{k|k+1}(. | x_next) = N(mean, var I) :
    le pont gaussien évalué en x0 = x̂_0(x_next). Pour k = 0 : (x̂_0(x_next), 0)."""
    x0_hat = denoiser(x_next, alphas[k + 1], prior)
    if k == 0:
        return x0_hat, 0.0
    return bridge_mean_var(x0_hat, x_next, alphas[k], alphas[k + 1])


def ddpm_step(x_next, k, alphas, prior, rng):
    """Une transition backward p_{k|k+1} : X_{k+1} = x_next -> X_k."""
    mean, var = ddpm_mean_var(x_next, k, alphas, prior)
    if k == 0:
        return mean                                                  # dernière étape : X_0 = x̂_0(X_1)
    return mean + np.sqrt(var) * rng.standard_normal(x_next.shape)


def ddpm_sample(N, alphas, prior, rng):
    """N chaînes backward X_n ~ N(0, I) -> X_{n-1} -> ... -> X_0."""
    x = rng.standard_normal((N, prior.d))
    for k in range(len(alphas) - 2, -1, -1):
        x = ddpm_step(x, k, alphas, prior, rng)
    return x


# ---------------------------------------------------------------------------------------------
# 4. Vraisemblance, posterior exact, évidence exacte
# ---------------------------------------------------------------------------------------------
def log_g0(x, pb):
    """log g_0(x) = log N(y; A x, sigma_y^2 I) (normalisée : Z = ∫ g_0 p_0 est la vraie évidence p(y)). (N,)"""
    return log_gauss(pb.y, x @ pb.A.T, pb.sigma_y ** 2 * np.eye(len(pb.y)))


def exact_posterior(prior, pb):
    """Le posterior exact, un mélange gaussien à covariance commune Sigma = (I + A^T A / sigma^2)^{-1} :
    moyennes Sigma (m_i + A^T y / sigma^2), poids ∝ w_i N(y; A m_i, A A^T + sigma^2 I)."""
    A, y, s2 = pb.A, pb.y, pb.sigma_y ** 2
    Sigma = np.linalg.inv(np.eye(prior.d) + A.T @ A / s2)
    Sigma = 0.5 * (Sigma + Sigma.T)
    post_means = (Sigma @ (A.T @ y[:, None] / s2 + prior.means.T)).T
    log_w = prior.log_weights + log_gauss(y, prior.means @ A.T, s2 * np.eye(len(y)) + A @ A.T)
    return GaussMixture(log_w - logsumexp(log_w), post_means, Sigma)


def log_evidence(prior, pb):
    """log Z = log p(y) = logsumexp_i [ log w_i + log N(y; A m_i, A A^T + sigma_y^2 I) ]."""
    A, y = pb.A, pb.y
    S = A @ A.T + pb.sigma_y ** 2 * np.eye(len(y))
    return logsumexp(prior.log_weights + log_gauss(y, prior.means @ A.T, S))


# ---------------------------------------------------------------------------------------------
# 5. Le cost-to-go : exact (oracle) et approximation DPS
# ---------------------------------------------------------------------------------------------
def log_g_oracle(x, a, prior, pb):
    """Le vrai cost-to-go g_k^*(x) = p(y | X_k = x) = ∫ g_0(x_0) p(x_0 | X_k = x) dx_0, avec a = alphas[k] :
    log g_k^*(x) = logsumexp_i [ log r_i(x) + log N(y; A((1-a) m_i + sqrt(a) x), (1-a) A A^T + sigma_y^2 I) ].
    Vaut log g_0 en a = 1 et log Z en a = 0. (N,)"""
    A, y = pb.A, pb.y
    S = (1 - a) * A @ A.T + pb.sigma_y ** 2 * np.eye(len(y))
    mu = (1 - a) * (prior.means @ A.T)[None, :, :] + np.sqrt(a) * (x @ A.T)[:, None, :]   # (N, K, d_y)
    return logsumexp(log_responsibilities(x, a, prior) + log_gauss(y, mu, S), axis=1)


def log_g_dps(x, a, prior, pb):
    """Approximation DPS du cost-to-go : g_k(x) ≈ g_0(x̂_0(x)) (Dirac en x̂_0 au lieu de p(x_0 | x_k)). (N,)"""
    return log_g0(denoiser(x, a, prior), pb)


def grad_log_g_dps(x, a, prior, pb):
    """∇_x log g_0(x̂_0(x)) = J(x) A^T (y - A x̂_0(x)) / sigma_y^2 (J symétrique). (N, d)"""
    x0 = denoiser(x, a, prior)
    v = ((pb.y[None, :] - x0 @ pb.A.T) @ pb.A) / pb.sigma_y ** 2
    return denoiser_jvp(x, a, prior, v)


# ---------------------------------------------------------------------------------------------
# 6. DCPS (Janati et al. 2024, Algorithme 1 et Annexe A.2)
#    On coupe [0, n] en L blocs 0 = k_0 < k_1 < ... < k_L = n. Dans le bloc l (de k_{l+1} à k_l), le vrai
#    cost-to-go est remplacé par un potentiel intermédiaire g_l, plus simple, vu depuis X_m à travers le pont.
# ---------------------------------------------------------------------------------------------
def _dcps_bridge(x, a_m, a_l, prior, pb):
    """Ce qui sert à log ĝ_{m,l} et à son gradient (a_m = alphas[m], a_l = alphas[k_l], k_l <= m, m >= 1) :
    la moyenne du pont mu(x) = c0 x̂_0(x) + c1 x entre x̂_0(x) et x, ses coefficients, la covariance S
    et les responsabilités r en x (calculées une seule fois, elles resservent pour la jacobienne)."""
    c0, c1, var = bridge_coefs(a_l, a_m)
    r = np.exp(log_responsibilities(x, a_m, prior))                       # (N, K)
    mu = c0 * denoiser(x, a_m, prior, r) + c1 * x                          # (N, d)
    S = pb.sigma_y ** 2 * np.eye(len(pb.y)) + var * pb.A @ pb.A.T          # (d_y, d_y)
    return mu, c0, c1, S, r


def log_g_dcps(x, a_m, a_l, prior, pb):
    """log ĝ_{m,l}(x), le potentiel du bloc l vu depuis X_m = x (éq. 3.6 et A.7). (N,)
    - Potentiel intermédiaire (éq. 3.10) : g_l(z) = N(sqrt(a_l) y; A z, sigma_y^2 I). Pour k_l = 0, c'est g_0.
    - ĝ_{m,l}(x) = E[g_l(X_{k_l})] quand X_{k_l} suit le pont N(mu(x), var I) entre x̂_0(x) et x.
      Comme g_l est gaussien, c'est explicite : N(sqrt(a_l) y; A mu(x), sigma_y^2 I + var A A^T)."""
    mu, _, _, S, _ = _dcps_bridge(x, a_m, a_l, prior, pb)
    return log_gauss(np.sqrt(a_l) * pb.y, mu @ pb.A.T, S)


def grad_log_g_dcps(x, a_m, a_l, prior, pb):
    """∇_x log ĝ_{m,l}(x) = (c0 J(x) + c1 I) A^T S^{-1} (sqrt(a_l) y - A mu(x)) : dérivée en chaîne à travers
    mu(x) = c0 x̂_0(x) + c1 x, avec J = ∂x̂_0/∂x symétrique (même idée que grad_log_g_dps). (N, d)"""
    mu, c0, c1, S, r = _dcps_bridge(x, a_m, a_l, prior, pb)
    v = np.linalg.solve(S, (np.sqrt(a_l) * pb.y[None, :] - mu @ pb.A.T).T).T @ pb.A   # gradient en mu, (N, d)
    return c0 * denoiser_jvp(x, a_m, prior, v, r) + c1 * v


def dcps_sample(N, alphas, prior, pb, rng, L=3, M=50, n_grad=2, gamma=1e-2, zeta=1.0):
    """N tirages approchés du posterior par DCPS. Paramètres par défaut : ceux du papier pour le jouet (Annexe C).
    L : nombre de blocs ; M : pas de Langevin au début de chaque bloc ; n_grad : pas de gradient par transition
    (noté K dans le papier) ; gamma : pas de Langevin ; zeta : longueur du pas de gradient normalisé.
    Les N tirages sont indépendants les uns des autres : pas de particules, pas de poids. (N, d)"""
    n = len(alphas) - 1
    ks = np.linspace(0, n, L + 1).round().astype(int)                     # 0 = k_0 < k_1 < ... < k_L = n
    x = rng.standard_normal((N, prior.d))                                 # X_n ~ N(0, I)
    for l in range(L - 1, -1, -1):
        m, a_l = ks[l + 1], alphas[ks[l]]                                 # le bloc l va de m = k_{l+1} à k_l

        # Étape 1 : Langevin « apprivoisé » (éq. A.5-A.6), qui vise pi_m ∝ ĝ_{m,l} p_m.
        # Le score de p_m est donné par le débruiteur (formule de Tweedie) : c'est score().
        for _ in range(M):
            g = grad_log_g_dcps(x, alphas[m], a_l, prior, pb) + score(x, alphas[m], prior)
            pas = gamma / (1 + gamma * np.linalg.norm(g, axis=1, keepdims=True))   # le gradient est « apprivoisé »
            x = x + pas * g + np.sqrt(2 * gamma) * rng.standard_normal(x.shape)

        # Étape 2 : on descend le bloc. La transition visée est ∝ ĝ_{j,l}(x_j) p_{j|j+1}(x_j | x_{j+1}).
        # On l'approche par N(mu, diag(exp(rho))) en minimisant le critère variationnel (éq. 3.8).
        for j in range(m - 1, ks[l] - 1, -1):
            mu_p, var_p = ddpm_mean_var(x, j, alphas, prior)              # transition DDPM p_{j|j+1} = N(mu_p, var_p I)
            if j == 0:                                                    # dernière transition : X_0 = x̂_0(X_1)
                x = mu_p
                break
            mu, rho = mu_p.copy(), np.full_like(x, np.log(var_p))         # initialisation : la transition DDPM
            for _ in range(n_grad):
                z = rng.standard_normal(x.shape)
                xj = mu + np.exp(rho / 2) * z                             # un tirage (astuce de reparamétrisation)
                g = grad_log_g_dcps(xj, alphas[j], a_l, prior, pb)
                # Critère (3.8) : -log ĝ(xj) + ||mu - mu_p||^2 / (2 var_p) - 1/2 sum(rho - exp(rho) / var_p)
                grad_mu = -g + (mu - mu_p) / var_p
                grad_rho = -g * np.exp(rho / 2) * z / 2 - 0.5 * (1 - np.exp(rho) / var_p)
                # Pas de gradient normalisé : (mu, rho) avance d'une longueur zeta (Algorithme 1).
                # Le code officiel normalise mu et rho séparément ; ici on suit le papier.
                norme = np.linalg.norm(np.hstack([grad_mu, grad_rho]), axis=1, keepdims=True)
                mu, rho = mu - zeta * grad_mu / norme, rho - zeta * grad_rho / norme
            x = mu + np.exp(rho / 2) * rng.standard_normal(x.shape)
    return x


# ---------------------------------------------------------------------------------------------
# 7. Métrique et comparaison des méthodes
# ---------------------------------------------------------------------------------------------
def sliced_wasserstein(X, Y, n_proj=1000, seed=0):
    """Distance de Wasserstein tranchée SW_2 entre deux nuages de même taille (N, d) : moyenne, sur des
    directions θ uniformes sur la sphère, de W_2^2 entre les projections 1D (en 1D, il suffit de trier),
    puis racine. Directions fixées par `seed` : toutes les méthodes sont comparées sur les mêmes θ."""
    assert X.shape == Y.shape, "même nombre de points (rééchantillonner une sortie pondérée avant)"
    rng = np.random.default_rng(seed)
    theta = rng.standard_normal((X.shape[1], n_proj))
    theta /= np.linalg.norm(theta, axis=0, keepdims=True)
    px, py = np.sort(X @ theta, axis=0), np.sort(Y @ theta, axis=0)
    return float(np.sqrt(((px - py) ** 2).mean()))


def exact_sample(N, alphas, prior, pb, rng):
    """N tirages du vrai posterior, avec la signature d'un échantillonneur (alphas ne sert pas).
    Passé à evaluer(), il donne le « plancher » : la distance SW entre deux nuages finis du même posterior,
    c'est-à-dire le bruit de la mesure elle-même. Aucune méthode ne peut faire mieux en moyenne."""
    return exact_posterior(prior, pb).sample(N, rng)


def evaluer(sampler, alphas, prior, pb, R=10, N=2000):
    """Lance R fois sampler(N, alphas, prior, pb, rng) et renvoie les R distances SW au vrai posterior. (R,)
    Répétition r : la méthode tourne avec la graine r et la référence (N tirages du vrai posterior) a la
    graine 1000 + r. Deux méthodes évaluées ainsi voient les mêmes graines ET la même référence.
    Une méthode qui renvoie des points pondérés (filtre particulaire) doit rééchantillonner avant."""
    post = exact_posterior(prior, pb)
    sw = np.empty(R)
    for r in range(R):
        x = sampler(N, alphas, prior, pb, np.random.default_rng(r))
        sw[r] = sliced_wasserstein(x, post.sample(N, np.random.default_rng(1000 + r)))
    return sw


# ---------------------------------------------------------------------------------------------
# 8. L'expérience de la partie 04 : DCPS sur le jouet 2D, 10 répétitions, boxplots
#    python notebooks/toy.py  ->  resultats/04_dcps_jouet.csv et resultats/04_dcps_jouet.png
#    Pour ajouter une méthode à la comparaison (DPS, ...) : une ligne de plus dans `methodes`.
# ---------------------------------------------------------------------------------------------
if __name__ == "__main__":
    from functools import partial
    from pathlib import Path

    import matplotlib.pyplot as plt

    BLEU, ORANGE = "#2a78d6", "#eb6834"         # bleu = vrai posterior, orange = DCPS (couleurs du notebook 01)
    R, N = 10, 2000
    prior, alphas = make_prior(d=2, seed=0), make_alphas(n=1000)
    sigmas = [1.0, 0.1]                         # sigma_y = 1 : le problème du notebook 01 ; 0.1 : observation précise
    methodes = {                                # nom -> sampler(N, alphas, prior, pb, rng)
        "plancher": exact_sample,               # vrai posterior contre vrai posterior : le bruit de la mesure SW
        "DCPS M=50": partial(dcps_sample, M=50),
        "DCPS M=500": partial(dcps_sample, M=500),
    }

    res = {}
    for s in sigmas:
        pb = make_problem(prior, d_y=1, sigma_y=s, seed=10)   # mêmes A, x* et bruit : seul sigma_y change
        for nom, sampler in methodes.items():
            res[nom, s] = evaluer(sampler, alphas, prior, pb, R, N)
            print(f"sigma_y = {s:<4} {nom:<11} SW médiane = {np.median(res[nom, s]):.3f}  "
                  f"(min {res[nom, s].min():.3f}, max {res[nom, s].max():.3f})")

    dossier = Path(__file__).resolve().parent.parent / "resultats"
    dossier.mkdir(exist_ok=True)
    with open(dossier / "04_dcps_jouet.csv", "w", encoding="utf-8") as f:   # un fichier facile à fusionner
        f.write("methode,sigma_y,repetition,sliced_wasserstein\n")
        for (nom, s), sw in res.items():
            for r, v in enumerate(sw):
                f.write(f"{nom},{s},{r},{v:.4f}\n")

    # Figure : à gauche, une répétition (sigma_y = 1) ; à droite, les R répétitions pour chaque sigma_y
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 1 + len(sigmas), figsize=(14, 4.4), gridspec_kw={"width_ratios": [1.3, 1, 1]})
    pb = make_problem(prior, d_y=1, sigma_y=1.0, seed=10)
    x_dcps = dcps_sample(N, alphas, prior, pb, np.random.default_rng(0), M=500)    # = répétition 0 d'evaluer
    x_vrai = exact_posterior(prior, pb).sample(N, np.random.default_rng(1000))      # = sa référence
    ax = axes[0]
    ax.scatter(*x_dcps.T, s=3, color=ORANGE, alpha=0.5, label="DCPS, M = 500")
    ax.scatter(*x_vrai.T, s=3, color=BLEU, alpha=0.5, label="vrai posterior")   # par-dessus : l'orange visible = erreur
    t = np.linspace(-22, 22, 2)
    ax.plot(t, (pb.y[0] - pb.A[0, 0] * t) / pb.A[0, 1], color="black", lw=1, ls="--", label="droite $Ax = y$")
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
