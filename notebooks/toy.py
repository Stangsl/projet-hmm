"""
toy.py -- le jouet du papier DCPS (mélange de 25 gaussiennes), en numpy, en dimension d quelconque.

Tout ce dont les notebooks 02 (filtre particulaire), 03 (DPS) et 04 (DCPS) ont besoin, en forme close :
débruiteur exact et sa jacobienne, score, pont gaussien, DDPM, posterior exact, évidence exacte log p(y),
cost-to-go exact g_k^*, approximation DPS de g_k^* et son gradient, distance de Wasserstein tranchée (SW).

Conventions (celles du papier et du notebook 01) :
  - alphas[k] est l'alpha CUMULÉ (le "alpha barre" du DDPM), alphas[0] = 1, alphas[n] ~ 0 ;
  - X_k = sqrt(alpha_k) X_0 + sqrt(1 - alpha_k) eps ;
  - la plupart des fonctions prennent a = alphas[k] (un réel) plutôt que k : aucune variable globale ;
  - x : tableau (N, d) ; y : (d_y,) ; A : (d_y, d) ; les log-densités sont normalisées (vraies densités).
Avec make_prior(d=2, seed=0) et make_problem(prior, d_y=1, sigma_y=1.0, seed=10), on retrouve exactement
le prior et le problème du notebook 01 (y = -14.61).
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



# 1. Le prior, le planning, le problème inverse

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
    """log r_i(x) = log P(composante i | X_k = x), avec r_i(x) ∝ w_i N(x; sqrt(a) m_i, I). (N, K)"""
    lj = _log_joint(x, a, prior)
    return lj - logsumexp(lj, axis=1, keepdims=True)


def denoiser(x, a, prior):
    """Débruiteur exact x̂_0(x) = E[X_0 | X_k = x] = sqrt(a) x + (1 - a) sum_i r_i(x) m_i. (N, d)"""
    r = np.exp(log_responsibilities(x, a, prior))
    return np.sqrt(a) * x + (1 - a) * r @ prior.means


def score(x, a, prior):
    """∇ log p_k(x) = -x + sqrt(a) sum_i r_i(x) m_i  (= (sqrt(a) x̂_0(x) - x) / (1 - a) : Tweedie). (N, d)"""
    r = np.exp(log_responsibilities(x, a, prior))
    return -x + np.sqrt(a) * r @ prior.means


def denoiser_jvp(x, a, prior, v):
    """J(x) v, où J = ∂x̂_0/∂x = sqrt(a) (I + (1 - a) C(x)) et C(x) = sum_i r_i (m_i - m̄)(m_i - m̄)^T
    (covariance des centres sous les responsabilités, m̄ = sum_i r_i m_i).
    J est symétrique : J^T v = J v, d'où les gradients du type ∇_x f(x̂_0(x)) = J(x) ∇f(x̂_0). (N, d)"""
    m = prior.means
    r = np.exp(log_responsibilities(x, a, prior))                  # (N, K)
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
def bridge_mean_var(x0, xk, aj, ak):
    """Loi de X_j sachant X_0 = x0 et X_k = xk (j < k) : N(mean, var I). Éq. (A.2)-(A.3).
    aj = alphas[j], ak = alphas[k]."""
    mean = (np.sqrt(aj) * (1 - ak / aj) / (1 - ak)) * x0 + (np.sqrt(ak / aj) * (1 - aj) / (1 - ak)) * xk
    var = (1 - aj) * (1 - ak / aj) / (1 - ak)
    return mean, var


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
# 6. Métrique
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
