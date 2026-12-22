"""Kern: lineares Semi-Gradient-TD in erwarteter Aktualisierung mit harter Zielkopie alle k Schritte.

Eine Periode hält die Zielgewichte z fest und macht k Schritte w <- w + alpha (b + B z - C w) mit C = Phi' D Phi, B = gamma Phi' D P Phi, b = Phi' D r, A = C - B.
Daraus folgt geschlossen w_neu = M z + S_k b mit S_k = alpha * Summe_{i<k} (I - alpha C)^i und M = I - S_k A. Gerechnet wird in einer
Orthonormalbasis V des Zeilenraums der gewichteten Merkmale (Null-Richtungen ändern sich durch kein Update und bleiben stehen); C wird dort einmal
in Eigenwerte zerlegt, so dass jedes k (auch 20 000) gleich teuer und ohne Aufsummieren von Schritt zu Schritt auswertbar ist."""

from dataclasses import dataclass, field

import numpy as np

K_GRENZE = 20000          # bis zu dieser Periode gilt das Urteil für jedes k (ab großem k über den Grenzwert)
EINS_TOLERANZ = 1e-9      # ein Radius gilt als stabil, wenn er unter 1 - EINS_TOLERANZ liegt


@dataclass(frozen=True)
class Aufgabe:
    """Eine Bewertungsaufgabe: Merkmale phi (n, m), Übergänge P, Belohnungen r, Abzinsung gamma, Datenverteilung d, Startgewichte w0, Gewichtung mu des Fehlers."""
    phi: np.ndarray
    P: np.ndarray
    r: np.ndarray
    gamma: float
    d: np.ndarray
    w0: np.ndarray
    mu: np.ndarray
    v: np.ndarray = field(init=False)
    basis: np.ndarray = field(init=False)     # V: (m, rang)
    C: np.ndarray = field(init=False)         # reduziert
    B: np.ndarray = field(init=False)         # reduziert
    b: np.ndarray = field(init=False)         # reduziert
    eigenwerte: np.ndarray = field(init=False)
    eigenvektoren: np.ndarray = field(init=False)

    def __post_init__(self):
        n = len(self.r)
        basis = zeilenraum(self.phi, self.d)
        D = self.d[:, None]
        C = basis.T @ (self.phi.T @ (D * self.phi)) @ basis
        B = self.gamma * basis.T @ (self.phi.T @ (D * (self.P @ self.phi))) @ basis
        b = basis.T @ (self.phi.T @ (self.d * self.r))
        lam, Q = np.linalg.eigh(0.5 * (C + C.T))
        for name, wert in (("v", np.linalg.solve(np.eye(n) - self.gamma * self.P, self.r)), ("basis", basis), ("C", C), ("B", B), ("b", b),
                           ("eigenwerte", lam), ("eigenvektoren", Q)):
            object.__setattr__(self, name, wert)

    @property
    def A(self) -> np.ndarray:
        return self.C - self.B

    @property
    def lambda_max(self) -> float:
        return float(self.eigenwerte.max())

    @property
    def rang(self) -> int:
        return self.basis.shape[1]


def zeilenraum(phi: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Orthonormale Basis des Zeilenraums der mit sqrt(d) gewichteten Merkmale."""
    _, s, vt = np.linalg.svd(phi * np.sqrt(d)[:, None], full_matrices=False)
    return vt[s > 1e-9 * s[0]].T


def kleinster_realteil(aufgabe: Aufgabe) -> float:
    """Kleinster Realteil der Eigenwerte von A = Phi' D (I - gamma P) Phi auf dem Zeilenraum; unter 0 läuft das Lernen ohne Zielkopie bei kleinem Schrittmaß davon."""
    return float(np.linalg.eigvals(aufgabe.A).real.min())


def schrittfaktoren(aufgabe: Aufgabe, alpha: float, k):
    """(I - alpha C)^k und S_k = alpha * Summe_{i<k} (I - alpha C)^i für eine Periode k (Skalar oder Array), geschlossen über die Eigenwerte von C."""
    lam, Q = aufgabe.eigenwerte, aufgabe.eigenvektoren
    k = np.asarray(k, dtype=np.float64)
    q = 1.0 - alpha * lam
    with np.errstate(over="ignore", invalid="ignore"):
        potenz = q ** k[..., None]
    summe = (1.0 - potenz) / lam
    return np.einsum("ij,...j,lj->...il", Q, potenz, Q), np.einsum("ij,...j,lj->...il", Q, summe, Q)


def periodenmatrix(aufgabe: Aufgabe, alpha: float, k):
    """M und c der Abbildung w_neu = M w + c über eine Periode (k Schritte mit festem Ziel), im reduzierten Raum. k darf ein Array sein."""
    _, S = schrittfaktoren(aufgabe, alpha, k)
    return np.eye(aufgabe.rang) - S @ aufgabe.A, S @ aufgabe.b


def spektralradius(M: np.ndarray):
    """Größter Betrag der Eigenwerte; auch für einen Stapel von Matrizen. Nicht endliche Matrizen zählen als unendlich."""
    M = np.asarray(M)
    stapel = M.reshape((-1,) + M.shape[-2:])
    gut = np.isfinite(stapel).all(axis=(1, 2))
    aus = np.full(len(stapel), np.inf)
    if gut.any():
        aus[gut] = np.abs(np.linalg.eigvals(stapel[gut])).max(axis=1)
    return float(aus[0]) if M.ndim == 2 else aus


def radien(aufgabe: Aufgabe, alpha: float, ks) -> np.ndarray:
    """Spektralradius je Periode für viele k auf einmal."""
    ks = np.asarray(ks, dtype=np.float64)
    return spektralradius(periodenmatrix(aufgabe, alpha, ks)[0])


def radius_angepasst(aufgabe: Aufgabe) -> float:
    """Spektralradius der angepassten Iteration (jedes Ziel voll anpassen, k -> unendlich): C^{-1} B; hängt nicht am Schrittmaß."""
    return spektralradius(np.linalg.solve(aufgabe.C, aufgabe.B))


def stabil(radius) -> np.ndarray:
    return np.asarray(radius) < 1.0 - EINS_TOLERANZ


def bereiche(ks, maske) -> list:
    """Zusammenhängende Läufe von True in `maske` als Liste (erstes k, letztes k); ks aufsteigend."""
    aus, start, vor = [], None, None
    for k, gut in zip(ks, maske):
        if gut and start is None:
            start = int(k)
        if not gut and start is not None:
            aus.append((start, vor))
            start = None
        vor = int(k)
    if start is not None:
        aus.append((start, vor))
    return aus


def stabile_perioden(aufgabe: Aufgabe, alpha: float, grenze: int = K_GRENZE) -> list:
    """Alle stabilen Perioden von 1 bis `grenze` als Liste zusammenhängender Bereiche.

    Gerechnet wird jedes k bis zu der Periode k0, ab der (1 - alpha lambda)^k für alle Eigenwerte unter 1e-13 liegt. Von dort an ist M_k bis auf Rundung
    gleich dem Grenzwert für k gegen unendlich, und dessen Urteil gilt für alle weiteren k (gegen die vollständige Rechnung geprüft in den Tests)."""
    q = float(np.abs(1.0 - alpha * aufgabe.eigenwerte).max())
    if q >= 1.0:
        k0 = grenze
    else:
        k0 = 1 if q == 0.0 else min(grenze, max(1, int(np.ceil(np.log(1e-13) / np.log(q)))))
    ks = np.arange(1, grenze + 1)
    maske = np.empty(grenze, dtype=bool)
    maske[:k0] = stabil(radien(aufgabe, alpha, ks[:k0]))
    if k0 < grenze:
        maske[k0:] = stabil(radius_angepasst(aufgabe))
    return bereiche(ks, maske)


def _affin_potenz(M: np.ndarray, c: np.ndarray, x0: np.ndarray, m: int) -> np.ndarray:
    """x_m für x_{j+1} = M x_j + c (wiederholtes Quadrieren der erweiterten Matrix)."""
    n = len(x0)
    Z = np.zeros((n + 1, n + 1))
    Z[:n, :n] = M
    Z[:n, n] = c
    Z[n, n] = 1.0
    with np.errstate(over="ignore", invalid="ignore"):
        Y = np.linalg.matrix_power(Z, int(m))
        return Y[:n, :n] @ x0 + Y[:n, n]


def zustand(aufgabe: Aufgabe, alpha: float, k: int, t: int):
    """Gewichte w und Zielgewichte z (volle Länge) nach t Schritten: ganze Perioden geschlossen, der Rest der laufenden Periode ebenso."""
    V = aufgabe.basis
    y0 = V.T @ aufgabe.w0
    nullteil = aufgabe.w0 - V @ y0
    m, j = divmod(int(t), int(k))
    if j == 0 and m > 0:          # am Periodenende: Ziel = Gewichte zu Beginn der gerade abgeschlossenen Periode
        m, j = m - 1, int(k)
    M, c = periodenmatrix(aufgabe, alpha, int(k))
    ym = _affin_potenz(M, c, y0, m)
    with np.errstate(over="ignore", invalid="ignore"):
        if j:
            potenz, S = schrittfaktoren(aufgabe, alpha, j)
            y = potenz @ ym + S @ (aufgabe.b + aufgabe.B @ ym)
        else:
            y = ym
        return V @ y + nullteil, V @ ym + nullteil


def werte(aufgabe: Aufgabe, w: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        return aufgabe.phi @ w


def fehlerwurzel(diff: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Wurzel des mit mu gewichteten Quadratmittels entlang der letzten Achse; inf, wenn nicht endlich.

    Vor dem Quadrieren wird durch den größten Betrag geteilt, sonst würden schon Werte ab etwa 1,3e154 als Überlauf gelten."""
    with np.errstate(over="ignore", invalid="ignore"):
        m = np.abs(diff).max(axis=-1, keepdims=True)
        teiler = np.where(np.isfinite(m) & (m > 0), m, 1.0)
        e = teiler[..., 0] * np.sqrt((diff / teiler) ** 2 @ mu)
    return np.where(np.isfinite(e), e, np.inf)


def fehler(aufgabe: Aufgabe, w: np.ndarray) -> float:
    """Wurzel des mit mu gewichteten mittleren quadratischen Wertfehlers; inf, wenn die Werte nicht mehr endlich sind."""
    with np.errstate(over="ignore", invalid="ignore"):
        diff = aufgabe.phi @ w - aufgabe.v
    return float(fehlerwurzel(diff, aufgabe.mu))


def verlauf(aufgabe: Aufgabe, alpha: float, k: int, punkte) -> np.ndarray:
    """Fehler nach den in `punkte` genannten Schrittzahlen."""
    return np.array([fehler(aufgabe, zustand(aufgabe, alpha, k, t)[0]) for t in punkte])


def td_punkt(aufgabe: Aufgabe) -> np.ndarray:
    """Die Gewichte, bei denen das Lernen stehen bliebe (A w = b), in voller Länge; bei jedem k dasselbe. Ist A nicht regulär, die kleinste-Norm-Lösung."""
    y = np.linalg.lstsq(aufgabe.A, aufgabe.b, rcond=None)[0]
    nullteil = aufgabe.w0 - aufgabe.basis @ (aufgabe.basis.T @ aufgabe.w0)
    return aufgabe.basis @ y + nullteil
