# A sharp threshold for holographic entanglement after a random Ising quench

Paper: [holographic-entanglement-random-ising-quench.pdf](holographic-entanglement-random-ising-quench.pdf)

Yitzchak Shmalo

Qubits start in the plus state and every pair is coupled by an Ising term with an independent Gaussian
coupling of strength g over root n. With the time written as 4 g^2 t^2 = tau log n, the paper shows that for a
fixed number of regions of fixed size the entropies lie in the holographic entropy cone with high probability
when tau > 1/2, and that monogamy of mutual information fails with probability tending to one half when
tau < 1/2. It also finds the leading term of every information quantity of single qubits.

- `holographic-entanglement-random-ising-quench.pdf` is the compiled paper.
- `main.tex`, `diagrams.tex` and `figures/` are its source. Build with `tectonic main.tex` or with
  `pdflatex main.tex` run three times.
- The Python files are the programs listed under "Code and data availability" in the paper. They need NumPy;
  some also use Matplotlib, mpmath, SymPy or NetworkX. No proof depends on them.
