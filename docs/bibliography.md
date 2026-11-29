# Bibliography

Each entry has a verification status:

* **[verified]**: every field checked against the source or a primary index (date given).
* **[partly verified]**: the fields checked are listed. The rest are from memory and could be wrong.
* **[unverified]**: from memory only.

None of the current tests depend on numbers taken from these works.

## Mechanics and numerical methods
* Goldstein, H., Poole, C., Safko, J. *Classical Mechanics*, 3rd ed. Addison-Wesley, 2002. Lagrangian mechanics, Koenig decomposition. [unverified]
* Baumgarte, J. "Stabilization of constraints and integrals of motion in dynamical systems." *Computer Methods in Applied Mechanics and Engineering* 1 (1972) 1-16. doi:10.1016/0045-7825(72)90018-7. Constraint stabilisation (optional in the trough phase). [partly verified 2026-11-29: author, title, journal, year and DOI from the MaRDI index; volume and pages not checked]
* Hairer, E., Nørsett, S. P., Wanner, G. *Solving Ordinary Differential Equations I: Nonstiff Problems*, 2nd ed. Springer, 1993, Sec. II. **This is the basis of DOP853, the default integrator**, together with the original DOP853 Fortran code by Hairer and Wanner (http://www.unige.ch/~hairer/software.html). [partly verified 2026-11-29: the title, authors, section and Fortran-code page match the references in SciPy's `DOP853` docstring (scipy 1.18.1, `scipy/integrate/_ivp/rk.py`); edition and year not checked]
* Dormand, J. R., Prince, P. J. "A family of embedded Runge-Kutta formulae." *Journal of Computational and Applied Mathematics* 6(1) (1980) 19-26. The Dormand-Prince 5(4) pair behind SciPy's `RK45`, one of the cross-check integrators in `test_solver_independence`. It is **not** the basis of DOP853. [partly verified 2026-11-29: matches SciPy's `RK45` docstring reference]
* Hairer, E., Wanner, G. *Solving Ordinary Differential Equations II: Stiff and Differential-Algebraic Problems*, 2nd ed. Springer, 1996. Radau IIA (cross-check integrator). [unverified]
* Virtanen, P. et al. "SciPy 1.0: fundamental algorithms for scientific computing in Python." *Nature Methods* 17 (2020) 261-272. [unverified]
* Meurer, A. et al. "SymPy: symbolic computing in Python." *PeerJ Computer Science* 3 (2017) e103. [unverified]

## Trebuchet dynamics
* Denny, M. "Siege engine dynamics." *European Journal of Physics* 26 (2005) 561-577. [partly verified 2026-11-29: all fields match the citation in West, Ross and Flesher, arXiv:1005.0176, ref. 11; the journal itself was not checked]
* Siano, D. B. "Trebuchet Mechanics." Self-published technical report, 3 February 2006, 65 pp. Associated website "Algorithmic Beauty of Trebuchets", http://www.algobeautytreb.com/. **Used as the published benchmark** (`tests/test_validation_siano.py`). [verified 2026-11-29: title, author and date from the title page of the copy supplied by the project owner. The earlier "2001" date was wrong]
* Chevedden, P. E., Eigenbrod, L., Foley, V., Soedel, W. "The trebuchet." *Scientific American* 273(1) (July 1995) 66-71. Historical and mechanical overview. [partly verified 2026-11-29: authors, title, magazine and July 1995 from medievalists.net; volume 273 and start page 66 from the file name of a University of Arkansas copy; end page not checked]

## Aerodynamics (for Phase 5)
* Hoerner, S. F. *Fluid-Dynamic Drag*. Published by the author, 1965. Drag coefficients of spheres and bluff bodies. [unverified]
* Achenbach, E. "Experiments on the flow past spheres at very high Reynolds numbers." *Journal of Fluid Mechanics* 54 (1972) 565-575. Drag crisis. [partly verified 2026-11-29: author, title, publisher (Cambridge, JFM) and 1972 copyright from the Cambridge Core page; volume and pages not checked]
