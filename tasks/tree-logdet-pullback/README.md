# Log-determinant gradients on a block tree with global observations

## Problem Background

Consider a vector-valued field with three coordinates per vertex. Local
quadratic energies couple adjacent vertices of a tree in different coordinate
frames. A set of aggregate observations adds a dense term to the precision
matrix. To fit these interactions, one needs the log normalizer and its
derivatives with respect to *every* local block and observation vector, not
just a linear solve for one load.

Write the precision as `A = Q + U Uᵀ`, where `Q` has diagonal blocks `D_i`
and oriented edge blocks `Q_ij = B_e`, `Q_ji = B_eᵀ`. For `P = A⁻¹`,
the identity `d log det A = tr(P dA)` gives the gradients
`P_ii`, `2 P_ij` and `2 P U`. The off-diagonal blocks need not be symmetric.
Swapping an edge's endpoints must transpose its gradient.

## Mathematical Certificate

The checker uses only the inputs and the proposed outputs. Let `X` be half
the proposed observation gradient and `T = I − Uᵀ X`. The equation
`Q X = U T` uniquely specifies `X = A⁻¹ U`. Since `Q` is positive definite,
`T = (I + Uᵀ Q⁻¹ U)⁻¹` is also positive definite. A rank downdate then gives

    Q⁻¹ = P + X T⁻¹ Xᵀ,            det A = det Q / det T.

Apply the first identity only on vertices and edges. Denote the resulting
candidate vertex covariances by `S_i` and the two-vertex covariances by
`C_e` (each contains both incident `S_i` blocks). Require positive
definiteness and check, with each local inverse embedded on its coordinates,

    Q = Σ_e embed(C_e⁻¹) − Σ_i (degree(i) − 1) embed(S_i⁻¹),
    log det A = Σ_i (degree(i) − 1) log det S_i − Σ_e log det C_e − log det T.

**Why this is sufficient.** Root the tree anywhere. Draw a centered Gaussian
at the root with the given covariance, then draw each child conditionally on
its parent from their proposed edge Gaussian. The shared diagonal blocks
ensure, by induction, that every edge marginal is exactly the proposed one.
The joint density is the product of edge densities divided by each vertex
density to the power `degree(i) − 1`. Its quadratic term and normalization
constant give the two identities above. Matching the input precision thus
fixes every proposed marginal, and the rank correction fixes every gradient.
This argument does not assume the solver's elimination order or use a
reference output. Numerical bounds are specified in `instruction.md`.

## Baseline & Algorithmic Headroom

The reference first orients the tree, then eliminates its three-coordinate
vertices in child-before-parent order. Each Schur update touches just one
parent, with all observation columns processed together. A reverse sweep
recovers only the requested inverse blocks and the response to the
observations. A single Cholesky factorization of the small observation
system supplies the Woodbury correction and the determinant adjustment.
For fixed vertex block size, the work is `O(n r² + r³)` and storage is
`O(n r + r²)`; neither the full precision nor its dense inverse is formed.

The remaining bottleneck is the dependency schedule. Independent leaves
can be processed in batches, but a long spine limits the benefit of
level-by-level traversal. Eliminating independent degree-two vertices
between successive branch points can shorten the critical path, provided
the reverse traversal reconstructs the original edge blocks, including
their orientations. Branching and long-spine trees have separate timing
gates. Both families vary edge orientations, node labels and input order;
the out-of-distribution regime grows both dimension and observation count
and weakens the anchors.
