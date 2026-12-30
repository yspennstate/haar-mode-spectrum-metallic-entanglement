# Haar mode spectrum, metallic entanglement: a two layer free fermion circuit

PDF: [haar-mode-spectrum-metallic-entanglement.pdf](haar-mode-spectrum-metallic-entanglement.pdf)

Paper and programs.

- haar-mode-spectrum-metallic-entanglement.pdf, haar-mode-spectrum-metallic-entanglement.tex: the paper.
- figures.py, figs/: the 23 data figures (python figures.py [name ...]); the other two are drawn in LaTeX.
- check_identity.py, check_identity.out: the window identity against quadrature, and the table of mean variances.
- one_circuit.py, one_circuit.out: the window averaged variance of single circuits (open problem 2).
- one_window.py, one_window.out: check of the one window proof at finite N.
- compare_wire.py, compare_wire.out: the comparison with the clean wire (Lemma and Theorem of the section on one
  circuit) and the limits of the Rényi entropies.

The programs need Python with numpy and matplotlib. Set OPENBLAS_NUM_THREADS=1; the matrices are small and more
threads are slower.
