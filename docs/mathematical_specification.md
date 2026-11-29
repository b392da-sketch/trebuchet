# Mathematical specification (Phase 1)

Status: covers the engine as implemented in `trebsim` 0.1.0 (hinged- and
fixed-counterweight trebuchets with a sling). Every equation here is either
generated symbolically by the code (`src/trebsim/symbolic.py`) or implemented
by hand and cross-checked by a test listed in `docs/validation.md`.

Scope and safety: this is an educational, virtual model. A successful
simulation does not certify any real machine as safe, and nothing here is a
construction recommendation.

## 1. Conventions

* SI units throughout (m, kg, s, rad; degrees only in user-facing config).
* Planar motion in the vertical x-y plane. x points in the direction of
  throw, y up. Origin on the ground directly below the main pivot; pivot at
  `(0, H)`.
* All angles are **absolute** (measured from a fixed direction, not relative
  to another body). This keeps the mass matrix compact and makes friction at
  joints depend on clearly defined relative rates.

## 2. Classification of statements

Following spec section 10, each modelling statement belongs to one class:

| Class | Examples in this engine |
|---|---|
| Established physical principle | Euler-Lagrange equations, energy theorem, Newton's 2nd law for the system, Froude similarity of frictionless vacuum throws |
| Simulation-derived observation | "with the default geometry the hinged counterweight throws about 36 % further than the fixed one" |
| Empirical engineering approximation | constant drag coefficient, constant-magnitude Coulomb friction torque |
| Uncertain / unvalidated assumption | rigid massless sling, instantaneous release, rigid frame, point-mass projectile |

## 3. Lagrangian formulation (generic, `symbolic.py`)

For bodies *i* with mass $m_i$, centroidal inertia $I_i$, CoM position
$\mathbf r_i(\mathbf q)$ and absolute orientation $\vartheta_i(\mathbf q)$:

$$T = \sum_i \tfrac12 m_i\,\dot{\mathbf r}_i\cdot\dot{\mathbf r}_i + \tfrac12 I_i\,\dot\vartheta_i^2,
\qquad \dot{\mathbf r}_i = J_i(\mathbf q)\,\dot{\mathbf q}$$

(Koenig's decomposition), and $V = \sum_i m_i g\, y_i(\mathbf q)$.
Because $T$ is quadratic in $\dot{\mathbf q}$, $T=\tfrac12\dot{\mathbf q}^\top M(\mathbf q)\dot{\mathbf q}$ with
$M = \partial^2 T/\partial\dot{\mathbf q}^2$. The Euler-Lagrange equations

$$\frac{d}{dt}\frac{\partial T}{\partial \dot q_k}-\frac{\partial T}{\partial q_k}+\frac{\partial V}{\partial q_k}=Q_k$$

become

$$M(\mathbf q)\,\ddot{\mathbf q} = \mathbf Q(\mathbf q,\dot{\mathbf q}) - \mathbf c(\mathbf q,\dot{\mathbf q}) - \mathbf G(\mathbf q),\qquad
\mathbf c = \dot M\dot{\mathbf q} - \frac{\partial T}{\partial \mathbf q},\quad \dot M=\sum_k \frac{\partial M}{\partial q_k}\dot q_k,\quad \mathbf G=\frac{\partial V}{\partial\mathbf q}.$$

SymPy forms $T$, $V$, $M$, $\mathbf c$, $\mathbf G$, all point Jacobians $J$
and the convective terms $\dot J\dot{\mathbf q}=\sum_k \partial(J\dot{\mathbf q})/\partial q_k\,\dot q_k$,
then generates NumPy code with common-subexpression elimination. Point
accelerations are $\ddot{\mathbf r}=J\ddot{\mathbf q}+\dot J\dot{\mathbf q}$.

$M$ is symmetric positive definite for positive masses/inertias (tested at
random configurations); the linear system is solved directly each step.

## 4. Models

### 4.0 Model contract (`models/base.py`)

The engine (section 5) is shared by all machine types and is machine-agnostic.
Everything machine-specific comes from the model:

| Supplied by the model | Used by the engine for |
|---|---|
| bodies and points as SymPy kinematics (any names, any coordinate order) | equations of motion, energies, point kinematics |
| `projectile_point` (a point-mass body) and `sling_attachment_point` | trough constraint, release events, sling tension |
| `tracked_points` | timeline columns only |
| `initial_q`, `sling_length`, `trough_height` | initial conditions and trough phase |
| `sling_arm_angle(q)` | `sling_arm_angle` release mode |
| `support_point(q)` | reference point for angular momentum (moves with a mobile base) |
| `available_energy()` | denominator of the efficiencies and of the energy-residual normalisation |
| `dissipative_forces(q, qd)` | generalised friction |
| `assumptions` | the report |

Masses, inertias and body angular rates are read from the compiled
symbolic system, not from the configuration. The contract is checked
whenever a model is constructed. A test registers a mock machine with
renamed bodies, no counterweight and a reversed coordinate order, and checks
that it reproduces the fixed-counterweight throw exactly. The two current
models share their fixed-pivot geometry through
`models/counterweight_common.py`, not through the engine.


Shared parameters: pivot height $H$; arm lengths $L_1$ (pivot to sling
attachment) and $L_2$ (pivot to counterweight attachment); arm mass $m_a$,
CoM at signed distance $d_a$ from the pivot along the long arm, centroidal
inertia $I_a$; counterweight mass $M$, CoM at $L_c$ from its attachment,
centroidal inertia $I_c$; sling length $L_s$; projectile mass $m_p$.

With $\mathbf e=(\cos\theta,\sin\theta)$ (pivot to sling end):

| Point | Position |
|---|---|
| arm CoM | $(0,H)+d_a\mathbf e$ |
| sling attachment (tip) | $(0,H)+L_1\mathbf e$ |
| counterweight hinge | $(0,H)-L_2\mathbf e$ |
| counterweight CoM | hinge $+L_c(\sin\varphi,-\cos\varphi)$ |
| projectile | tip $+L_s(\cos\psi,\sin\psi)$ |

### 4.1 Hinged counterweight (3 DOF), `models/hinged_cw.py`

$\mathbf q=(\theta,\varphi,\psi)$. $\varphi$ is the counterweight's angle
from the downward vertical; it is a free coordinate. The arm/counterweight
block of the mass matrix (with $m_p=0$) is

$$M_{2\times2}=\begin{pmatrix} I_a+m_a d_a^2+M L_2^2 & M L_2 L_c\sin(\theta-\varphi)\\ M L_2 L_c\sin(\theta-\varphi) & I_c+M L_c^2\end{pmatrix},$$

which the test suite verifies symbolically against the textbook compound
double pendulum (substituting $\theta_1=\theta-\pi/2$).

### 4.2 Fixed counterweight (2 DOF), `models/fixed_cw.py`

$\mathbf q=(\theta,\psi)$ with $\varphi=\theta+(\varphi_0-\theta_0)$: the
counterweight is welded to the arm in the orientation it has at $t=0$. At
$t=0$ the two models are therefore geometrically identical, so differences
between them are due to the hinge alone.

These are *different* systems with different equations of motion (spec
section 2); only the derivation machinery is shared.

### 4.3 Dissipation

Generalised friction forces enter as $\mathbf Q$:

* main pivot: $Q_\theta \mathrel{+}= -c_p\dot\theta - \tau_p\tanh(\dot\theta/\epsilon)$
* counterweight hinge (relative rate $\omega_r=\dot\varphi-\dot\theta$):
  $\tau_h = -c_h\omega_r - \tau_{h,c}\tanh(\omega_r/\epsilon)$, $Q_\varphi\mathrel{+}=\tau_h$, $Q_\theta\mathrel{-}=\tau_h$ (action-reaction)

$\tanh$ regularisation (default $\epsilon=10^{-3}$ rad/s) replaces the
discontinuous sign function so that adaptive solvers stay efficient; it
underestimates friction only when $|\omega|\lesssim\epsilon$. Constant
Coulomb torque is an *empirical approximation*: real bearing friction scales
with the bearing load, which is a planned refinement (the pivot load is
already computed, section 6). Power $\mathbf Q\cdot\dot{\mathbf q}\le 0$
always, so dissipation is non-negative by construction.

## 5. Phases and events (`engine.py`)

### 5.1 Ground (trough) phase

The pouch rests on a horizontal trough at height $h_t$. Holonomic
constraint $c(\mathbf q)=y_p(\mathbf q)-h_t=0$ with normal force $\lambda\ge 0$
and optional Coulomb friction $-\mu\lambda\,\mathrm{sgn}(\dot x_p)$:

$$\begin{pmatrix} M & -B^\top\\ J_y & 0\end{pmatrix}\begin{pmatrix}\ddot{\mathbf q}\\ \lambda\end{pmatrix}=
\begin{pmatrix}\mathbf Q-\mathbf c-\mathbf G\\ -\dot J_y\dot{\mathbf q}-2\alpha\dot c-\alpha^2 c\end{pmatrix},\qquad B=J_y-\mu\,\mathrm{sgn}(\dot x_p)J_x .$$

$J_x,J_y$ are the rows of the projectile Jacobian. The last row is the
constraint differentiated twice (index reduction), with optional
critically-damped Baumgarte stabilisation (gain $\alpha$, default 0; drift
is monitored instead and stays below $10^{-10}$ m at default tolerances).

Initial condition: arm at $\theta_0$, counterweight at $\varphi_0$, all at
rest; $\psi_0=\arcsin\big((h_t-y_{tip})/L_s\big)$ puts the pouch on the
trough forward of the tip.

**Lift-off event:** $\lambda(t)=0$ crossing downward (terminal). This is a
unilateral-contact condition: beyond it the trough would have to pull.

### 5.2 Swing phase

Unconstrained $M\ddot{\mathbf q}=\mathbf Q-\mathbf c-\mathbf G$. Events:

* **Release** (terminal), one of
  * `velocity_angle`: projectile velocity direction $\beta=\operatorname{atan2}(v_y,v_x)$
    falls through the target $\alpha$ (velocity rotates clockwise as the
    sling whips over). Backward-downward directions ($\beta<-\pi/2$) are
    mapped to $\pi$ to avoid the atan2 branch cut; a release with
    $v_x\le0$ or $v_y\le0$ raises a warning.
  * `sling_arm_angle`: $\psi-\theta$ (continuous, unwrapped) crosses the
    target. This models a release pin/hook geometry.
* **Ground strike** (terminal): $y_p=h_t$ crossing downward.

**Sling tension** is recovered from Newton's law on the projectile,
$\mathbf F_s=m_p(\ddot{\mathbf r}_p-\mathbf g)-\mathbf F_{contact}$, projected on
the unit vector from projectile to tip. A negative value means a real
sling would go slack and the rigid-sling model is invalid; the engine warns.

### 5.3 Flight phase (`ballistics.py`)

$$m\dot{\mathbf v}=m\mathbf g-\tfrac12\rho C_d A\,|\mathbf v-\mathbf w|(\mathbf v-\mathbf w)$$

(uniform steady wind $\mathbf w$; `atmosphere="vacuum"` removes drag).
Landing event $y=y_{land}$ downward. The apex is located by root-finding
$v_y=0$ on the dense output. Constant $C_d$, no lift/spin/deformation:
Phase 5 will extend this.

### 5.4 Solvers

`scipy.integrate.solve_ivp`; default DOP853, an explicit Runge-Kutta 8(5,3) method (Hairer, Nørsett & Wanner, *Solving ODEs I*, Sec. II, and their DOP853 Fortran code; see bibliography) with
$r_{tol}=10^{-10}$, $a_{tol}=10^{-12}$; every method, tolerance and maximum
step is user-configurable. Events are located by the solver's root finding
on the dense output. Determinism: no randomness anywhere; identical inputs
give bitwise-identical outputs (tested).

## 6. Diagnostics and derived quantities

* **Energy balance.** The dissipated work $W$ is integrated as an extra
  state ($\dot W=-\mathbf Q\cdot\dot{\mathbf q}+\mu\lambda\,\mathrm{sgn}(\dot x_p)\dot x_p$).
  The residual $r(t)=T+V+W-E_0$ is reported at every sample, normalised by
  the model's available energy $E_{avail}$; a warning is raised above $10^{-6}$.
  The ideal trough constraint does no work (scleronomic), so it does not
  appear. A small residual is necessary but not sufficient for accuracy:
  errors that conserve energy (timing, event location) are invisible to it.
* **Per-run error estimate** (optional, `simulate(cfg, check_convergence=True)`):
  the throw is repeated with rtol and atol divided by 100, and the relative
  change of range, release speed, release time and apex height is reported.
  This estimates the numerical error of that run, not the modelling error.
* **Support load:** $\mathbf R=\sum_i m_i(\ddot{\mathbf r}_i-\mathbf g)-\mathbf F_{contact}$,
  the total force the frame exerts on the moving assembly (Newton's 2nd law),
  reported over time. For the fixed-pivot models this is the main-pivot load.
* **Efficiencies** (all dimensionless). $E_{avail}$ comes from the model
  (`available_energy()`); for both counterweight models it is
  $M g\,\Delta h_{max}$, with $\Delta h_{max}$ the largest possible fall of the
  counterweight CoM (hinged: to $H-L_2-L_c$; fixed: to $H-|\mathbf r_c-\text{pivot}|$).
  * `efficiency_vs_available` $=\tfrac12 m_p v_r^2/E_{avail}$.
  * `efficiency_vs_released` $=\tfrac12 m_p v_r^2/(V_0-V_r)$: the share of the
    potential energy released before the release instant that ends up in
    the projectile.
  * `range_efficiency` $=R/R_{ideal}$ with $R_{ideal}=2E_{avail}/(m_p g)$: vacuum,
    45°, ground level, all available energy in the projectile.
* **Range** (`range_from_origin`) is the landing $x$ measured from the frame
  origin (ground below the main support at $t=0$).

## 7. Similarity and scaling

For frictionless vacuum throws the only dimensional parameters are lengths,
masses and $g$. Scaling all lengths by $s$, masses by $s^3$ and inertias by
$s^5$ leaves the dimensionless equations unchanged with time scaled by
$\sqrt s$: range $\propto s$, speeds $\propto\sqrt s$, efficiencies
invariant (Froude similarity, tested). Uniform mass scaling changes
nothing. This exact similarity **breaks** once friction (fixed torques),
drag ($\propto$ area, i.e. $s^2$, versus weight $\propto s^3$) or structural
stress (load $\propto s^3$ over area $\propto s^2$, so stress $\propto s$)
enter. That is the quantitative reason why an enlarged machine does not
behave like its model (spec section 9), and it is the basis for the future
Scale Laboratory.

## 8. Analytical reference models (`analytical.py`, Phase 2)

* Simple pendulum, exact: $T=4\sqrt{L/g}\,K(\sin^2(\theta_0/2))$ (parameter form of $K$).
* Physical pendulum: same with $L_{eq}=I_O/(md)$.
* Double pendulum normal modes: eigenvalues of $M_0^{-1}K_0$; equal case $\omega^2=(g/l)(2\mp\sqrt2)$.
* Compound double pendulum equations, hand-derived (independent of SymPy).
* Vacuum ballistics with release height; optimal angle $\tan\alpha^*=v/\sqrt{v^2+2gh}$.
* Quadratic drag: vertical fall $v=v_t\tanh(gt/v_t)$, $s=(v_t^2/g)\ln\cosh(gt/v_t)$;
  horizontal without gravity $v=v_0/(1+kv_0t)$, $x=\ln(1+kv_0t)/k$.
* Ideal counterweight bound $v^2=2Mg\Delta h/m_p$, $R=2M\Delta h/m_p$.

## 9. Known limitations (to be lifted in later phases)

Rigid massless sling with no slack dynamics; point-mass projectile; no
aerodynamics before release; rigid, fixed frame (no rolling base, rocking
or ground interaction); no structural deformation; release is instantaneous;
machine motion after release is not simulated; friction torques not load
dependent; no published-experiment validation yet.
