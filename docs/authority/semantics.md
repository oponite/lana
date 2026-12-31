# Lana Mathematical Semantics

***Tl/dr:***

*A basic idea in information theory is that information can be treated very much like a physical quantity, such as mass or energy.*

**Claude E. Shannon, 1985**

Lana takes this premise literally as a computational design principle: information state is represented explicitly and may be transformed, combined, and resolved by the language.

## 0. Scope and Semantic Authority

This document is the mathematical authority for Lana's `STATE`, `STATE_DIST`,
`Information`, and the operations defined on them. It defines their domains,
results, assumptions, and mathematical boundary behavior. `docs/authority/SPEC.md`
defines source-language forms, observable errors, effects, and availability.
`docs/authority/BYTECODE.md` defines encoding, and `docs/authority/VM.md` defines runtime
representation and resources.

The other Lana documents have narrower roles:

1. `docs/authority/SPEC.md` defines programmer-visible language behavior.
2. `docs/authority/BYTECODE.md` defines LABC representation and instruction encoding.
3. `docs/authority/VM.md` defines execution architecture and resource behavior.
4. `README.md` introduces the user-facing language.

If another document or implementation disagrees with a mathematical definition
here, this document takes precedence. Language behavior that is not a
mathematical definition belongs in `docs/authority/SPEC.md`.

## 0.1 Information model

### Immutable derivations

Provenance is an immutable derivation DAG attached to a value and is not part
of that value's mathematics. Mathematical equality ignores derivation identity.
`evidence(v, label)` and `assume(v, proposition)` create explicit roots; labels
carry no hidden inference rule. Every successful Information operation creates
a node only after its mathematical result has validated. `condition`, sampling,
and explicit approximation do not advance the revision. A successfully
committed `observe` advances the VM revision exactly once; failed observation
publishes no value and advances no revision.

Each node has the canonical fields `id = [task_lineage, local_sequence]`,
`revision`, `kind`, `operation`, ordered `inputs`, `source`, `exactness`,
operation-specific `details`, `outcome`, and `reason`. IDs are deterministic
within a seeded execution and contain no addresses, allocation order, wall
clock time, or generated prose. Task cloning preserves origin IDs and clones
the DAG with memoization. `derivation(v)` returns this record as ordinary maps
and arrays. `explain(v)` uses a fixed renderer over the same fields.

Sampling records the seed lineage and remains a read. `estimate_measure`
records explicit approximation. Failed observation and resolution may attach an
unpublished failure-node ID to the structured error, but never expose a partial
value.

Lana represents information separately from the concrete value it may describe.
For a measurable value domain $X$, define

```math
\operatorname{Information}(X)=
\operatorname{Definite}(X)
\;|\;\operatorname{Possibility}(X)
\;|\;\operatorname{Distribution}(X)
\;|\;\operatorname{Joint}(X)
\;|\;\operatorname{Paths}(X).
```

The alternatives have different meanings and must not be silently coerced:

- `Definite(x)` contains exactly one known value $x\in X$.
- `Possibility(S)` contains a valid set or relation of candidates $S\subseteq X$
  without assigning probabilities to those candidates.
- `Distribution(\mu)` contains a probability measure $\mu$ over $X$.
- `Joint` contains one law or supported lazy law over named variables in a
  product domain. It is not a collection of unrelated marginal fields.
- `Paths` contains guarded alternatives produced by uncertain execution. A
  path is not another representation of a joint law.


A quantum state is a future specialized information domain with additional
physical constraints. Lana does not interpret ordinary unresolved or
probabilistic information as quantum information.

Every information value has a domain, a validity condition, and a declared
evaluation boundary. An operation that cannot be performed exactly must return
an explicit unsupported-operation error. Sampling, finite precision, and
Monte Carlo estimation are not implicit replacements for exact semantics.

For each value type $T$, let $(X_T,\Sigma_T)$ be its measurable domain. A
definite value denotes the Dirac measure $\delta_x$ when embedded in a
distribution. A finite possibility is a nonempty finite subset of $X_T$. A
finite distribution is a sequence $(x_i,w_i)_{i=1}^m$ with distinct supported
values, $w_i>0$, and $\sum_iw_i=1$. Runtime floating-point weights are valid
only after the normalization and tolerance checks in `docs/authority/SPEC.md`; zero,
negative, non-finite, and materially non-normalized weights are invalid.

### 0.1.1 Information operations

The operations below are semantically distinct:

```math
\begin{aligned}
\operatorname{project}(I,N)&:\operatorname{Joint}(X)\to\operatorname{Joint}(X_N),\\
\operatorname{condition}(I,e)&:\operatorname{Information}(X)\to\operatorname{Information}(X),\\
\operatorname{observe}(I,e)&:\operatorname{Information}(X)\to\operatorname{Information}(X),\\
\operatorname{sample}(I)&:\bigl(\operatorname{Distribution}(X)\;|\;\operatorname{Joint}(X_N)\;|\;\operatorname{Paths}(X)\bigr)\to\operatorname{Definite}(X),\\
\operatorname{resolve}(I)&:\operatorname{Information}(X)\to\operatorname{Definite}(X).
\end{aligned}
```

`project` (or marginalize) is pure and returns a new view or law over the
requested named variables. An unknown variable, duplicate requested name, or
unsupported exact marginalization is an error. `condition` is pure refinement;
impossible evidence returns `LANA_ERR_INVALID_CONDITIONING` and does not mutate
the input. For finite Possibility and Distribution, definite evidence retains
one matching value; unweighted `Possibility` evidence retains the intersection.
Distribution weights on retained values are divided by their retained total.
The result keeps its information form and dependency identity, including for
singleton support. Joint evidence maps names to definite values. Paths reject
conditioning and observation until a path evidence model is specified.
`observe` is an external information event: it records or consumes
evidence in the execution context and returns the refined information or a
definite observed result. It is effectful even when its returned value is
immutable. `sample` is stochastic and read-only; it consumes the configured
random stream and returns one definite result. `resolve` is exact and succeeds
only for already definite information or a singleton after refinement. It may
not choose an arbitrary representative; a non-singleton returns
`LANA_ERR_UNRESOLVED_VALUE`.

For a joint assignment, sampling has the corresponding product-space form:

```math
\operatorname{sample}(J):\operatorname{Joint}(X_N)
\to\operatorname{Definite}\left(\prod_{n\in N}X_n\right).
```

The returned assignment is definite for every named variable. Sampling a
joint must not mutate the joint law or any of its projections.

General equality for distributions, joints, and path sets is unsupported unless
a later canonical representation makes it decidable. The existing concrete
`STATE` and `STATE_DIST` equality rules remain unchanged.

### 0.1.2 Joint information

A joint value has a finite canonical ordered set of unique variable names, a
domain descriptor for each variable, and a joint law or explicitly supported
lazy expression over their product space. The following constructions are
distinct:

1. `independent(x, y)` denotes the product of the supplied marginal laws.
2. `correlated(x, y)` denotes a law whose relationship is part of the joint
   object.
3. `conditional(x | y)` denotes a law or relation conditioned on named
   variables.

Combining two marginals does not imply correlation. Dependency edges used by a
runtime are derived composition or execution structure; they are not, by
themselves, the mathematical joint law. Cyclic relation definitions, duplicate
names, empty joints, and unsupported exact inference are invalid or unsupported
and must fail deterministically. Joint construction, projection, and
conditioning are immutable: the source joint remains unchanged.

For the first exact correlated representation, a finite joint law is

```math
J=\{(a_i,w_i)\}_{i=1}^m,
\qquad
a_i\in\prod_{n\in N}X_n,
\qquad
w_i>0,
\qquad
\sum_iw_i=1.
```

Equal assignments are canonicalized by summing their weights. Projection to
$M\subseteq N$ maps every $a_i$ to $a_i|_M$, combines equal projected
assignments, and preserves total mass. Conditioning on evidence $E$ retains
the rows satisfying $E$ and divides their weights by
$J(E)=\sum_{a_i\models E}w_i$. If $J(E)=0$, conditioning returns
`LANA_ERR_INVALID_CONDITIONING`. Sampling performs one weighted row selection;
it never samples each variable independently.

An independent product may remain lazy. Its law is the product measure
$\bigotimes_{n\in N}\mu_n$ and therefore does not assert correlation. A
relation-backed or conditional node must declare which of project, condition,
sample, and resolve it supports. An undeclared operation returns
`LANA_ERR_UNSUPPORTED_OPERATION`; it may not fall back to enumeration, sampling,
or an independence assumption.

Existing `STATE` values embed as `Definite(STATE)`. Existing `STATE_DIST`
values embed as `Distribution(STATE)`. These embeddings do not change the
observable behavior of `MEASURE`, `TRANSFORM`, `APPEND`, or
`SAMPLE_STATE_DIST`; their existing sections below remain authoritative.

More explicitly, for the embeddings $\eta_S(s)=\operatorname{Definite}(s)$
and $\eta_D(\mu)=\operatorname{Distribution}(\mu)$:

```math
\begin{aligned}
\operatorname{MEASURE}(\eta_S(s))&=\operatorname{MEASURE}(s),\\
\operatorname{TRANSFORM}(\eta_S(s),\Phi)&=\eta_S(\operatorname{TRANSFORM}(s,\Phi)),\\
\operatorname{APPEND}(\eta_S(a),\eta_S(b))&=\eta_D(\operatorname{APPEND}(a,b)),\\
\operatorname{sample}(\eta_D(\mu))&=\eta_S(\operatorname{SAMPLE\_STATE\_DIST}(\mu)).
\end{aligned}
```

These are compatibility identities, not alternate implementations. In
particular, embedding cannot add normalization, sampling, collapse, or a new
equality rule to an existing operation.

### 0.1.2a Finite information calculus (partial implementation)

The following operations read one declared finite named joint law. They do
not infer a law from provenance edges, sample, commit evidence, or change
its revision. An independent product of finite marginals may be
materialized only within the active budget. Opaque or lazy laws without
exact materialization are unsupported.

For a nonempty group of unique names `A`, project the joint to `A`,
combine equal assignments, and define entropy in bits:

```math
H(A)=-\sum_{a:p(a)>0}p(a)\log_2 p(a).
```

Zero-mass terms contribute zero without evaluating `log(0)`. This equals
expected natural-log `surprisal` divided by `ln(2)`. For groups `A` and
`B` from the same joint, including overlapping groups, define
`H(B|A)=H(A\cup B)-H(A)` and
`I(A;B)=H(A)+H(B)-H(A\cup B)`. Thus `H(A|A)=0` and
`I(A;A)=H(A)`. Results are finite nonnegative numbers. A mutual
information result in `[-1e-10,0)` from rounding may become zero;
a more negative result is numerical failure. Finite reference cases
use absolute error at most `1e-10` bits.

For three distinct single names `T,X,Y` in one finite joint `P`,
two-source BROJA fixes the `(T,X)` and `(T,Y)` marginals. Over
normalized nonnegative laws `Q` with those marginals, let
`M=min_Q I_Q(T;(X,Y))`. Let `a=I_P(T;X)`,
`b=I_P(T;Y)`, and `c=I_P(T;(X,Y))`. The four components are
`shared=a+b-M`, `unique_x=M-b`, `unique_y=M-a`, and
`synergy=c-M`; they sum to `c`. The optimization result is
`converged` only when every required marginal-cell and total-mass
residual is at most `1e-9` and a certified objective upper error bound
is at most `1e-6` bits. It reports that bound and the input revision.
Otherwise it is `unconverged` with a reason and residuals but no
components. Resource exhaustion is an error without a partial result.
This target-based quantity is distinct from `APPEND` synergy.

A finite Markov kernel `K(y|x)` is an immutable normalized row for each
Cartesian tuple of ordered finite input domains. Every output domain
member appears exactly once in declared order; weights are finite,
nonnegative, and each row sums to one within `1e-12` before one
normalization. The identity kernel gives probability one to its input.
Compatible composition obeys
`(L\circ K)(z|x)=\sum_y L(z|y)K(y|x)`. Kernels declare
conditional probabilities, not causation. A network consists of a finite
root joint and named child kernels with parent names and domains matching
their input domains. Its law is the root law multiplied by each child
kernel in topological order. Exact inference conditions this declared
law on definite named evidence and sums out unqueried variables.
Impossible evidence fails; no absent edge, independence, causal claim,
or approximate inference is supplied implicitly.

The existing `STATE` and `STATE_DIST` embeddings remain unchanged.
Forgetting a finite Distribution's weights returns its positive-mass
support as unweighted Possibility and records that probability was lost.
Assigning weights requires one caller-supplied positive finite weight
per candidate, no extra candidate, and a total within `1e-12` of one.
Neither operation mutates its input or resolves a non-singleton.
`resolve` remains the only exact singleton extraction; `sample` is
stochastic and `measure` is explicit. No general
`Distribution(STATE) -> STATE_DIST` cast or universal implicit
conversion is defined.

### 0.1.3 Information-aware execution

An execution path is the immutable tuple

```text
(path condition, environment delta, result information,
 pending effects, optional probability weight)
```

A finite value and everything derived from it share one source. Its outcomes
keep their identity through derivation, conditioning, and branching. A path
condition selects a set of outcomes of the guard's source. Within that path,
and within the matching alternative after the join, every value of that source
is restricted to those outcomes, and an alternative's weight is the sum of its
outcomes' weights. Values of one source combine outcome by outcome. They must
cover the same outcomes; otherwise the combination is unsupported. A path set
combines with an unresolved value of another source only when one operand
already contains the other's source. Independence is never assumed. Sources created in
different tasks are different sources; a value keeps its source when it moves
between tasks.

An unresolved Boolean used as an `if` guard creates guarded alternatives. Path
conditions remain separate from dependencies inside a joint law. Pure functions
map over each guarded path and preserve its condition and information. Joining
paths preserves conditions and results; it does not silently select or average
one alternative. An unweighted guard gives its paths no probability weight, so
sampling them is unsupported. A weighted guard retains its branch probabilities
through pure operations.

External I/O, printing, task creation, and host calls require definite inputs
unless an explicit per-path effect policy is present. The initial execution
semantics reject unresolved loop guards. Path count, memory, instruction, and
sampling limits are hard limits. Budget exhaustion, cancellation, or an
unsupported path join returns an error and exposes no partial result.

These path rules define a boundary for future quantum-compatible lowering.
Supported source operations and explicit unsupported cases are listed in
`docs/authority/SPEC.md`.

### 0.1.4 Definite dataset selection

Dataset filtering requires a definite Boolean. An unresolved predicate is an
error, not false. Sorting, grouping, and joining require definite keys, including
their nested values. A distribution, joint, or path is not implicitly resolved
or sampled to choose row membership or a key. This restriction also applies to
singleton inputs and to either side of an empty join. Failed materialization
publishes no partial result. These operations do not establish independence.
The aggregation and durable-evidence rules are below.

### 0.1.5 Dataset information and evidence

A registered dataset query evaluates every source and operator against
one fixed committed store revision. Row membership and keys follow the
definite-selection rule above. Filter, map, select, sort, limit, group,
and join retain each surviving cell's Information form, dependency,
support or weights, and derivation rather than extracting an ordinary
number. Projection or right-overwrite of a column does not erase the
source-row decision from evidence.

For an explicitly present empty group, `count=0` and `sum=0`.
For nonempty groups, `count` is definite because membership is
definite. `sum` folds numeric cells in source-row order using Core's
pure lift; `mean` divides that sum by definite count. `min` and `max`
lift pure comparison and selection across finite alternatives.
Two unresolved cells can combine only through one existing dependency
or a declared joint law. A provenance edge alone does not supply
that law. No aggregate samples, resolves, assumes independence, or
turns an unresolved value definite. Empty `mean`, `min`, and `max`
fail; so do unsupported forms, nonnumeric cells, and non-finite results.

Every dataset operator has an immutable derivation naming its operation,
ordered inputs, output, source revision, plan digest, and cell
derivations. Excluded filter rows record their definite false
predicate and its derivation; limit and unmatched joins record their
exclusion reason. Aggregates cite every contributing cell, including
cells that did not determine a minimum or maximum. These records
are historical evidence, not a probability law or a live
observation subscription.

Persisting a captured finite law preserves alternative alignment only for
an already shared dependency or declared relationship. Durable identities
are scoped to the first committed source batch that captures that relationship;
equal marginal values alone never identify a relationship. An identical batch
retry reasserts that batch's saved relationships, including after restart.

`dataset_values(snapshot)` reconstructs immutable native rows from one validated
historical snapshot. One decoding context preserves shared alternatives and
finite joint relationships across all its rows; equal outcomes in distinct
worlds remain distinct. Different saved dependencies are not identified by
equal marginal values. Each call allocates fresh local identities, so no
relationship is inferred across separate calls or snapshots.

Reconstruction is pure: it does not sample, observe, resolve, subscribe, or
publish a revision. A loaded law can be sampled repeatedly using the configured
random stream without changing that law or its saved snapshot. Replaying the
same seed and evaluation sequence replays the samples. Retaining sampled
outputs requires an explicit dataset update. Historical evidence remains on
the original snapshot; decoding does not invent a live observation history.

A source change is an ordered add, correction, or deletion at an
expected revision. All affected registered queries are recomputed
against the same candidate source revision. One atomic store commit
publishes the source and every resulting snapshot only when rows,
order, Information, derivations, and serialized bytes equal a clean
full rerun. Validation or evaluation failure publishes neither a source
revision nor a partial query revision. Storage I/O failure after a complete
commit record may leave the whole revision committed; it reports an uncertain
outcome and requires reopening and inspecting the batch before retry. Historical snapshots retain their original evidence
or report compacted history; they never substitute current rows.

## 0.2 Language type and object contracts

The source types, effects, failures, and object contract are specified
in `docs/authority/SPEC.md` under "Type, effect, and failure foundation" and
"Additive object source contract". They do not change the mathematical
Information forms defined above.

## 0.4 Bounded rule and tree learning

Learning examples have distinct stable IDs, definite declared features,
and definite targets. Training and holdout IDs are disjoint. A holdout
target is never read for candidate construction, ranking, threshold
choice, or hyperparameter choice. A candidate is evaluated on that
immutable holdout only after selection. `validated` requires at
least 20 holdout rows and one row per declared classification label.
Symbolic classification also requires holdout accuracy at least
`0.90`. A measured rule or model is a prediction, never proof of a
universal law or authorization to execute an action.

The first symbolic language is a disjunction of at most two conjunctions,
each with at most three distinct comparison atoms. Atoms compare one
declared feature to one like-typed constant with `eq`, `ne`, `lt`,
`le`, `gt`, or `ge`; ordering is numeric only. Optional `not`
negates one atom. Absent `and` or `or` restricts the form to one
atom or one clause respectively. Numeric constants are observed
training values or midpoints of adjacent distinct observed values;
categorical constants come from declared domains. Duplicate atoms
and contradictory clauses are discarded. A required missing
feature makes that training candidate invalid and a prediction
`unsupported`. No arbitrary arithmetic, recursion, learned program,
or effect enters this language.

Enumerate candidate rules by atom count, declared feature order,
allowed-operator order, constant order, then canonical syntax bytes.
The ordering key uses the sorted multiset of atom indices before the
canonical rule bytes; clause order uses lexicographically sorted atom-index
lists. Both partitions of unequal clause sizes are included. An atom may
occur once in each clause. Contradictory clauses are rejected over the
declared feature domain, not merely over observed training rows.
Equivalent truth vectors on training rows retain the first candidate.
Select the first zero-error rule; if none is found after complete
bounded enumeration, select minimum training error with enumeration
order breaking ties. Report every mistaken ID. `exhausted` means this
bounded language lacks a zero-error rule; `limit_exhausted` means
search stopped early. Validation never alters the selected rule.
New counterexamples join training only in a later version with a fresh
untouched holdout. Historical validation targets never feed future
candidate selection.

A decision tree chooses CART binary splits with strictly positive gain
and minimum leaf size. Numeric thresholds are midpoints of adjacent
distinct training values; Boolean/category splits test each declared
value against the rest. Missing values use the better training branch,
ties left. Gain is parent impurity minus row-count-weighted child
impurity: Gini for classification, mean squared error for regression.
Tie order is feature, threshold/category, then missing direction.
Classification leaves use majority label with declared-label tie order;
regression leaves use arithmetic mean.

A forest draws `N` rows with replacement per tree for `N` training
rows using seeded PCG32. Each split samples
`max(1,floor(sqrt(feature_count)))` distinct features without
replacement. Classification aggregates votes with declared-label
ties; regression averages predictions. Boosted regression starts
at the training mean and adds residual trees at learning rate `0.1`.
Binary boosted classification starts at log odds of positive-label
fraction clipped to `[1e-6,1-1e-6]`. In each round let
`p=sigmoid(score)`, `g=p-y`, and
`h=max(p(1-p),1e-6)`. A split maximizes child-minus-parent
`sum(g)^2/(sum(h)+1)` subject to positive gain and leaf size;
each leaf increment is `-sum(g)/(sum(h)+1)`. Add it at rate
`0.1` and classify at probability `0.5` with declared-label ties.
Multiclass boosting is unsupported. Prediction probabilities are
labeled uncalibrated.

## 0.5 Walk-forward evaluation

At fold `k`, test starts at
`initial_train + gap + k * step_size` and contains a complete
`test_size` slice in ascending observation-time and ID order.
Only earlier rows whose target became available strictly before
the first test observation time can enter fitting. The last
`max(20, ceil(eligible_count / 5))` eligible fitting rows form internal
validation; at least one earlier row must remain for training. Feature values
are available only when each feature's `available_at` is no
later than its row's `observed_at`. Test rows and targets never
enter training, feature normalization, threshold selection, or
early stopping.

Each fold starts a fresh model with seed `seed+k`; no weight, tree,
or selector state carries forward. A complete final test slice
is required, and an incomplete tail is reported but not scored.
If no fold or too few eligible rows exist, return
`insufficient_evidence`. Classification reports correct count
and total, with accuracy `correct / total`. If every prediction
has a complete normalized probability map and every true-label
probability is positive, log loss is the arithmetic mean of
`-ln(p_true)`. If a probability map is absent, log loss is
unavailable; if any `p_true` is zero, it is infinite and has
no finite numeric value. Classification ties use declared label
order. A finite log loss is reported only after those checks.
Regression reports MAE and RMSE. Aggregate metrics pool every
tested prediction, identifying repeated test IDs when folds
overlap; repeated tests are not presented as independent samples.
An invalid time, failed trainer, or non-finite prediction fails
the whole run without a partial score.

## 1. Mathematical Domains

### 1.1 STATE

Let the computational basis be the fixed ordered basis

```math
(|0\rangle,|1\rangle).
```

Matrix index $0$ therefore corresponds to $|0\rangle$, and matrix index $1$ corresponds to $|1\rangle$. In particular, $\rho_{00}$ is the upper-left entry and $\rho_{11}$ is the lower-right entry.

The domain of concrete Lana `STATE` values is

```math
\mathcal S
=
\left\{
\rho\in\mathcal L(\mathbb C^2)
\;\middle|\;
\rho=\rho^\dagger,\;
\rho\succeq0,\;
\operatorname{Tr}(\rho)=1
\right\}.
```

Here $\mathcal L(\mathbb C^2)$ denotes the linear operators on $\mathbb C^2$, $\rho^\dagger$ is the conjugate transpose, $\rho\succeq0$ means that $\rho$ is positive semidefinite, and $\operatorname{Tr}$ is the matrix trace. For distributional constructions, $\mathcal S$ carries the Borel measurable structure inherited from this finite-dimensional operator space.

Every $\rho\in\mathcal S$ has the canonical representation

```math
\rho=
\begin{pmatrix}
1-p & c \\
c^* & p
\end{pmatrix},
```

where

```math
0\le p\le1,
\qquad
c\in\mathbb C,
\qquad
|c|^2\le p(1-p).
```

Here

```math
p=\rho_{11},
\qquad
1-p=\rho_{00},
\qquad
c=\rho_{01},
\qquad
c^*=\rho_{10}.
```

These conditions are the global mathematical invariant for every concrete Lana `STATE`. The complex number $c$ is the canonical mathematical internal parameter.

The notation $c^*$ denotes the complex conjugate of $c$.

For $0<p<1$, define the normalized disposition

```math
d=
\frac{c}{\sqrt{p(1-p)}}.
```

The positivity condition implies

```math
d\in\mathbb C,
\qquad
|d|\le1.
```

At the probability boundaries

```math
p\in\{0,1\},
```

positive semidefiniteness forces $c=0$, and Lana defines

```math
d=0
```

by convention. Thus $c$ is canonical, while $d$ is a normalized representation derived from $(p,c)$ with an explicit boundary convention. No signed-real ordering or unrelated inequality on $d$ is part of Lana 1.0 semantics.

### 1.2 STATE_DIST

For a measurable space $E$, write $\operatorname{Dist}(E)$ for the set of probability distributions, equivalently probability measures, on $E$.

The mathematical type `STATE_DIST` is

```math
\operatorname{STATE_DIST}
=
\operatorname{Dist}(\mathcal S).
```

For an ordinary state $\rho\in\mathcal S$, the Dirac distribution

```math
\delta_\rho\in\operatorname{Dist}(\mathcal S)
```

assigns probability $1$ to $\rho$ and probability $0$ to every set that does not contain $\rho$. It embeds one concrete `STATE` as a degenerate `STATE_DIST`.

### 1.3 Core Type Signatures

The core operations have the signatures below. The parameter $\Phi$ ranges over the valid transforms defined in Section 3.

```math
\operatorname{MEASURE}:
\mathcal S
\rightarrow
\operatorname{Dist}(\{0,1\}),
```

```math
\operatorname{TRANSFORM}_\Phi:
\mathcal S
\rightarrow
\mathcal S,
```

and

```math
\operatorname{APPEND}:
\mathcal S\times\mathcal S
\rightarrow
\operatorname{STATE_DIST}.
```

Section 5 defines the lifted forms acting on `STATE_DIST` values.

## 2. MEASURE

### 2.1 Definition

For

```math
\rho=
\begin{pmatrix}
1-p & c \\
c^* & p
\end{pmatrix}
\in\mathcal S,
```

define computational-basis measurement by

```math
\operatorname{MEASURE}(\rho)
=
\operatorname{Bernoulli}(p).
```

Therefore

```math
P(1)=p,
\qquad
P(0)=1-p.
```

`MEASURE` returns a probability distribution. It does not automatically sample a classical scalar; sampling is a separate evaluation action defined in Section 5.6.

### 2.2 Interpretation

The diagonal entries of $\rho$ determine computational-basis outcome probabilities. The internal parameters $c$ and $d$ do not affect this measurement distribution.

`MEASURE` is read-only. It changes neither $p$, $c$, nor $d$, and it does not replace or collapse its input state.

### 2.3 Properties

`MEASURE` is well-defined for every concrete `STATE`, preserves its input, and depends only on the canonical probability $p$.

### 2.4 Proofs

**Theorem 2.1 (Measurement Well-Definedness).** For every $\rho\in\mathcal S$,

```math
\operatorname{MEASURE}(\rho)
\in
\operatorname{Dist}(\{0,1\}).
```

**Proof.** The `STATE` invariant gives $0\le p\le1$. Hence $p$ and $1-p$ are nonnegative and sum to $1$, so they define a Bernoulli probability distribution. $\square$

**Theorem 2.2 (Measurement State Preservation).** Applying `MEASURE` leaves its input state unchanged.

**Proof.** By definition, `MEASURE` reads $p$ and returns $\operatorname{Bernoulli}(p)$. It performs no state-producing or state-replacement step, so the input remains $\rho$. $\square$

**Theorem 2.3 (Internal-Parameter Independence).** If $\rho_1,\rho_2\in\mathcal S$ have the same $p$ and any valid internal parameters $c_1,c_2$, then

```math
\operatorname{MEASURE}(\rho_1)
=
\operatorname{MEASURE}(\rho_2).
```

**Proof.** Both sides equal $\operatorname{Bernoulli}(p)$ by Definition 2.1; $c$ and $d$ do not occur in that definition. $\square$

### 2.4 Named basis measurement

Lana defines these ordered binary bases:

```math
B_{\mathrm{computational}}=(|0\rangle,|1\rangle),
\qquad
B_x=(|+\rangle,|-\rangle),
```

where $|+\rangle=(|0\rangle+|1\rangle)/\sqrt2$, and

```math
B_y=(|+y\rangle,|-y\rangle),
\qquad
|+y\rangle=(|0\rangle+i|1\rangle)/\sqrt2.
```

Outcome $0$ always refers to the first vector in the named ordered basis. For
$\rho$ with canonical off-diagonal value $c=\rho_{01}$, define $q_B(\rho)$ as
the exact probability of outcome $1$ by

```math
q_{\mathrm{computational}}(\rho)=p,
\qquad
q_x(\rho)=\frac12-\operatorname{Re}(c),
\qquad
q_y(\rho)=\frac12+\operatorname{Im}(c).
```

The basis-aware result is always the existing binary distribution shape
$\operatorname{distribution}(1-q_B,q_B)$. Measurement is read-only and does
not collapse or otherwise mutate the input.

For a concrete `STATE`, probability, distribution, and classical sample modes
use this exact $q_B$. For a `STATE_DIST`, exact basis-aware sampling first draws
a concrete state $\rho\sim\mu$, then draws the binary outcome from
$\operatorname{Bernoulli}(q_B(\rho))$. Exact basis-aware probability and
distribution modes over `STATE_DIST` are intentionally unsupported until a
separate exact basis-expectation evaluator is defined.

### 2.5 Explicit Monte Carlo estimation

Lana provides an explicit approximate operation for basis-aware probability and
distribution measurement of a `STATE_DIST`. Given $N>0$ independent samples
$\rho_1,\ldots,\rho_N\sim\mu$, define

```math
\widehat q_{B,N}(\mu)=\frac1N\sum_{i=1}^N q_B(\rho_i).
```

`estimate_measure` returns $\widehat q_{B,N}$ in probability mode and
$\operatorname{distribution}(1-\widehat q_{B,N},\widehat q_{B,N})$ in
distribution mode. This regular sample-mean Monte Carlo estimator is a
deliberate language semantic, not an invisible runtime optimization. It is not
the exact mathematical probability $\int q_B(\rho)\,d\mu(\rho)$; accuracy is
sample-count dependent. No confidence interval is part of the result. The
runtime may use the existing seeded RNG and must not return a partial estimate
when cancellation or a resource limit interrupts the trials.

## 3. TRANSFORM

### 3.1 Definition

A valid concrete Lana transform is a deterministic, Borel-measurable function

```math
\Phi:\mathcal S\rightarrow\mathcal S.
```

For $\rho\in\mathcal S$, define

```math
\operatorname{TRANSFORM}_\Phi(\rho)
=
\Phi(\rho).
```

Mathematically, a transform returns a new `STATE`; language-level assignment is specified in `docs/authority/SPEC.md`.

### 3.2 Well-Formedness

If

```math
\Phi(\rho)=
\rho'=
\begin{pmatrix}
1-p' & c' \\
{c'}^* & p'
\end{pmatrix},
```

then validity requires

```math
0\le p'\le1,
\qquad
c'\in\mathbb C,
\qquad
|c'|^2\le p'(1-p').
```

A rule that is nondeterministic, not Borel-measurable, or violates these
conditions for any input in its declared domain is not a valid concrete
transform on that domain.

### 3.3 Composition

For valid transforms

```math
\Phi,\Psi:\mathcal S\rightarrow\mathcal S,
```

define ordinary function composition by

```math
(\Psi\circ\Phi)(\rho)
=
\Psi(\Phi(\rho)).
```

Define the identity transform by

```math
I(\rho)=\rho.
```

### 3.4 Properties

Valid transforms preserve `STATE` well-formedness, are closed under composition, compose associatively, and include the identity. Individual transforms need not be invertible.

Consequently, the set of valid Lana transforms forms a **monoid under function composition**, but not necessarily a group.

### 3.5 Proofs

**Theorem 3.1 (Transform Closure).** For a valid transform $\Phi$,

```math
\rho\in\mathcal S
\implies
\Phi(\rho)\in\mathcal S.
```

**Proof.** This is the codomain obligation in the definition $\Phi:\mathcal S\rightarrow\mathcal S$. $\square$

**Theorem 3.2 (Closure Under Composition).** If $\Phi$ and $\Psi$ are valid transforms, then $\Psi\circ\Phi$ is a valid transform.

**Proof.** For any $\rho\in\mathcal S$, validity of $\Phi$ gives $\Phi(\rho)\in\mathcal S$. Validity of $\Psi$ then gives $\Psi(\Phi(\rho))\in\mathcal S$. The composition of deterministic functions is deterministic, and the composition of Borel-measurable functions is Borel-measurable, so $\Psi\circ\Phi:\mathcal S\rightarrow\mathcal S$ is valid. $\square$

**Theorem 3.3 (Associativity of Transform Composition).** For valid transforms $\Phi$, $\Psi$, and $\Theta$,

```math
\Theta\circ(\Psi\circ\Phi)
=
(\Theta\circ\Psi)\circ\Phi.
```

**Proof.** For every $\rho\in\mathcal S$, both sides evaluate to $\Theta(\Psi(\Phi(\rho)))$. Therefore the functions are equal. $\square$

**Theorem 3.4 (Identity).** For every valid transform $\Phi$,

```math
I\circ\Phi
=
\Phi\circ I
=
\Phi.
```

**Proof.** The function $I$ is deterministic and maps every $\rho\in\mathcal S$ to the same element $\rho\in\mathcal S$, so it is valid. For every $\rho\in\mathcal S$, $I(\Phi(\rho))=\Phi(\rho)$ and $\Phi(I(\rho))=\Phi(\rho)$. $\square$

### 3.6 Interpretation

Lana 1.0 uses an abstract state semantics: every deterministic,
Borel-measurable endofunction on $\mathcal S$ is eligible to be a transform,
provided its output remains in $\mathcal S$.

If `STATE` is interpreted as a physical quantum state, physically realizable deterministic transformations satisfy stronger requirements, normally arising from completely positive trace-preserving maps on operators. Lana 1.0 does **not** require every abstract transform to be CPTP or physically realizable.

### 3.7 Lana 1.0 Registered Transforms

Lana 1.0 defines

```math
\operatorname{INVERT}(p,d)=(1-p,\overline d)
```

and

```math
\operatorname{NEUTRALIZE}(p,d)=(p,0).
```

Both rules are deterministic and continuous, hence Borel-measurable.
Conjugation preserves $|d|$, so `INVERT` preserves the unit-disk and boundary
invariants. `NEUTRALIZE` maps every disposition to the disk origin and
preserves $p$. Their exact expected-probability rules are $q\mapsto1-q$ and
$q\mapsto q$, respectively.

## 4. APPEND

### 4.1 Definition

For ordinary inputs $A,B\in\mathcal S$, `APPEND(A,B)` combines the represented binary events using Lana's independent probabilistic-OR modeling rule and returns a probability distribution over concrete output states.

Invoking `APPEND(A,B)` asserts independence of the two represented binary events **for that operation only**. Lana does not infer that all distinct `STATE` values are independent, and Lana 1.0 does not define `APPEND` for correlated events.

The internal distribution defined in Section 4.4 is a Lana modeling rule, not a consequence of probability theory or quantum mechanics.

### 4.2 Observable Probability

Let the input states have observable probabilities $p_A$ and $p_B$. Define

```math
p_C
=
p_A+p_B-p_Ap_B,
```

or equivalently

```math
p_C
=
1-(1-p_A)(1-p_B).
```

The output `STATE_DIST` has this fixed observable probability when both inputs are concrete `STATE` values.

### 4.3 Normalized Internal Values

Define the complex unit disk by

```math
\mathbb D
=
\{z\in\mathbb C:|z|\le1\}.
```

Let $d_A$ and $d_B$ be the normalized dispositions derived from the input states by Section 1.1. Thus

```math
d_A,d_B\in\mathbb D.
```

Define

```math
m_C
=
\frac{d_A+d_B}{2}
```

and

```math
\sigma_C
=
\frac{|d_A-d_B|}{2}.
```

Because $\mathbb D$ is convex, $m_C\in\mathbb D$, and $\sigma_C\ge0$.

### 4.4 Internal Distribution

For

```math
0<p_C<1,
\qquad
\sigma_C>0,
```

define the normalization constant

```math
Z(m,\sigma)
=
\int_{\mathbb D}
\exp\left(
-\frac{|z-m|^2}{2\sigma^2}
\right)
\,d^2z.
```

For $m\in\mathbb D$ and $\sigma>0$, the integrand is positive and continuous on the compact disk, so $0<Z(m,\sigma)<\infty$.

The normalized output disposition $d_C$ then has the truncated and renormalized circular complex-normal density

```math
f_C(d)
=
\frac{1}{Z(m_C,\sigma_C)}
\exp\left(
-\frac{|d-m_C|^2}{2\sigma_C^2}
\right),
\qquad
d\in\mathbb D,
```

with respect to two-dimensional Lebesgue measure $d^2d$ on the complex plane. By construction,

```math
\int_{\mathbb D}f_C(d)\,d^2d=1.
```

If $0<p_C<1$ and $\sigma_C=0$, the internal distribution is the Dirac distribution concentrated at

```math
d_C=m_C.
```

If

```math
p_C\in\{0,1\},
```

the internal distribution is the Dirac distribution concentrated at

```math
d_C=0.
```

These cases collectively define a probability distribution for $d_C$ without treating a degenerate case as an ordinary density $f_C$.

### 4.5 STATE_DIST Result

For every possible $d_C$ from Section 4.4, construct

```math
c_C
=
d_C\sqrt{p_C(1-p_C)}
```

and

```math
\rho_C
=
\begin{pmatrix}
1-p_C & c_C \\
c_C^* & p_C
\end{pmatrix}.
```

The ordinary `APPEND` result is the induced probability distribution of $\rho_C$:

```math
\operatorname{APPEND}(A,B)
\in
\operatorname{Dist}(\mathcal S).
```

### 4.6 Chaining

For concrete independent input events, the observable component chains as

```math
p_{AB}=1-(1-p_A)(1-p_B)
```

and

```math
p_{(AB)C}
=
p_{A(BC)}
=
1-(1-p_A)(1-p_B)(1-p_C).
```

More generally, for $n\ge1$ inputs satisfying the required independence assumptions,

```math
p_{\operatorname{APPEND}}
=
1-\prod_{i=1}^{n}(1-p_i).
```

This associativity applies only to the observable probability. The internal `STATE_DIST` construction is evaluated as a binary tree and is **not assumed associative**. Binary grouping therefore matters for the internal output distribution.

### 4.7 Properties

For ordinary `STATE` inputs, `APPEND` has bounded observable probability, produces only valid concrete states, and is commutative. Its observable probability is associative, while its internal distribution has no associativity guarantee.

### 4.8 Proofs

**Theorem 4.1 (APPEND Probability Bounds).** If $p_A,p_B\in[0,1]$, then $p_C\in[0,1]$.

**Proof.** Since $1-p_A,1-p_B\in[0,1]$, their product lies in $[0,1]$. Therefore $1-(1-p_A)(1-p_B)\in[0,1]$. $\square$

**Theorem 4.2 (APPEND STATE Validity).** Every concrete state in the output distribution is an element of $\mathcal S$.

**Proof.** Section 4.4 places every possible $d_C$ in $\mathbb D$, including the degenerate cases, so $|d_C|\le1$. Therefore

```math
|c_C|^2
=
|d_C|^2p_C(1-p_C)
\le
p_C(1-p_C).
```

Together with Theorem 4.1, the canonical matrix in Section 4.5 is Hermitian, positive semidefinite, and has trace $1$. Hence $\rho_C\in\mathcal S$. $\square$

**Theorem 4.3 (APPEND Commutativity).** For ordinary `STATE` inputs,

```math
\operatorname{APPEND}(A,B)
=
\operatorname{APPEND}(B,A).
```

**Proof.** The expression $1-(1-p_A)(1-p_B)$ is symmetric in $A$ and $B$. Also

```math
\frac{d_A+d_B}{2}
=
\frac{d_B+d_A}{2}
```

and

```math
\frac{|d_A-d_B|}{2}
=
\frac{|d_B-d_A|}{2}.
```

Thus $p_C$, $m_C$, and $\sigma_C$ are unchanged when the inputs are exchanged, so every branch of the internal-distribution definition and the induced output distribution is unchanged. $\square$

**Theorem 4.4 (Observable Associativity).** For three concrete inputs whose represented events satisfy the required independence assumptions,

```math
p_{(AB)C}
=
p_{A(BC)}
=
1-(1-p_A)(1-p_B)(1-p_C).
```

**Proof.** Applying $p_{XY}=1-(1-p_X)(1-p_Y)$ twice gives the displayed expression under either grouping. Induction on the number of inputs gives

```math
1-\prod_{i=1}^{n}(1-p_i).
```

$\square$

**Explicit limitation (internal non-associativity).** Lana 1.0 supplies no theorem or modeling rule equating the internal distributions of `APPEND(APPEND(A,B),C)` and `APPEND(A,APPEND(B,C))`. They may differ.

## 5. Composition and Evaluation Semantics

### 5.1 Evaluation Order

Nested core expressions follow the language's deterministic expression evaluation order. This document requires that the selected order be honored; parser and VM mechanics belong in their respective specifications.

For a binary `APPEND` tree, grouping is semantically meaningful. For example,

```text
APPEND(APPEND(A, B), C)
```

means:

1. evaluate `APPEND(A,B)`;
2. obtain a `STATE_DIST`;
3. apply lifted `APPEND` to that distribution and `C`.

It must not be silently rewritten as

```text
APPEND(A, APPEND(B, C))
```

because the internal distributions are not assumed equal.

### 5.2 Degenerate Embedding

Define

```math
\eta:\mathcal S\rightarrow\operatorname{Dist}(\mathcal S)
```

by

```math
\eta(\rho)=\delta_\rho.
```

This explicit embedding allows ordinary `STATE` and `STATE_DIST` values to participate uniformly in the lifted operations below.

### 5.3 Lifting Deterministic TRANSFORM

Not every valid concrete transform is runtime-admissible for distribution
lifting. A lifted transform must supply all three of the following:

1. a concrete `STATE` to `STATE` rule;
2. a proof that the rule preserves `STATE` validity; and
3. an exact rule for expected probability under its pushforward.

No conforming runtime may replace the third obligation with Monte Carlo
expectation estimation. A transform without that exact rule remains valid on
concrete `STATE` values but is unsupported on `STATE_DIST`.

For an admissible transform $\Phi:\mathcal S\rightarrow\mathcal S$, a distribution $\mu\in\operatorname{Dist}(\mathcal S)$, and every measurable set $E\subseteq\mathcal S$, define the pushforward distribution $\Phi_*\mu$ by

```math
(\Phi_*\mu)(E)
=
\mu(\Phi^{-1}(E))
```

Operationally, sample $\rho\sim\mu$ and return $\Phi(\rho)$. This defines

```math
\widehat{\operatorname{TRANSFORM}}_\Phi:
\operatorname{STATE_DIST}
\rightarrow
\operatorname{STATE_DIST},
\qquad
\widehat{\operatorname{TRANSFORM}}_\Phi(\mu)=\Phi_*\mu.
```

This lifting introduces no randomness beyond the randomness already represented by $\mu$.

### 5.4 Lifting APPEND

Let $K(A,B)$ denote the ordinary `APPEND(A,B)` output distribution defined by Sections 4.1–4.5.

Let $\mu,\nu\in\operatorname{Dist}(\mathcal S)$. For independent component draws

```math
\rho_A\sim\mu,
\qquad
\rho_B\sim\nu,
```

for every measurable set $E\subseteq\mathcal S$, define lifted `APPEND` as the distribution $\lambda$ satisfying

```math
\lambda(E)
=
\int_{\mathcal S}\int_{\mathcal S}
K(\rho_A,\rho_B)(E)
\,d\mu(\rho_A)\,d\nu(\rho_B)
```

Thus the fully distributed form has signature

```math
\widehat{\operatorname{APPEND}}:
\operatorname{Dist}(\mathcal S)\times\operatorname{Dist}(\mathcal S)
\rightarrow
\operatorname{Dist}(\mathcal S).
```

Equivalently: independently draw one component state from each input distribution, then apply the ordinary `APPEND` rule, including its conditional internal-distribution draw. The independent-input requirement is part of this lifted definition.

Using the embedding $\eta$ where necessary, the supported forms are

```math
\operatorname{STATE}\times\operatorname{STATE},
```

```math
\operatorname{STATE_DIST}\times\operatorname{STATE},
```

```math
\operatorname{STATE}\times\operatorname{STATE_DIST},
```

and

```math
\operatorname{STATE_DIST}\times\operatorname{STATE_DIST}.
```

Every form yields `STATE_DIST`. For distributed inputs, $p_C$ need not be fixed globally; it is computed conditionally from each sampled component pair.

### 5.5 Measurement of STATE_DIST

For $\mu\in\operatorname{STATE_DIST}$, let $X\in\{0,1\}$ denote the classical computational-basis outcome. Define `MEASURE` as the mixture distribution

```math
P(X=x)
=
\int_{\mathcal S}
P(X=x\mid\rho)
\,d\mu(\rho),
\qquad
x\in\{0,1\}.
```

This lifted operation has signature

```math
\widehat{\operatorname{MEASURE}}:
\operatorname{STATE_DIST}
\rightarrow
\operatorname{Dist}(\{0,1\}).
```

Writing $p(\rho)=\rho_{11}$, computational-basis measurement gives

```math
P(X=1)
=
\int_{\mathcal S}p(\rho)\,d\mu(\rho)
```

and

```math
P(X=0)
=
1-P(X=1).
```

This operation returns a distribution unless classical sampling is explicitly requested.

### 5.6 Sampling

For $\mu\in\operatorname{STATE_DIST}$,

```math
\operatorname{SAMPLE}(\mu)\sim\mu
```

denotes a stochastic evaluation that returns one concrete `STATE`. Sampling does not mutate its source distribution.

For a measurement result,

```math
X\sim\operatorname{Bernoulli}(p)
```

returns one classical binary scalar. This classical draw is distinct from `MEASURE`, which constructs the Bernoulli distribution, and from `SAMPLE` on `STATE_DIST`, which returns a concrete `STATE`.

### 5.7 Value semantics

`MEASURE`, `TRANSFORM`, `APPEND`, and sampling leave their mathematical inputs
unchanged. Assignment of a returned value is a language operation specified
in `docs/authority/SPEC.md`.

## 6. Boundary and Error Semantics

### 6.1 STATE Construction

A proposed canonical state is invalid if

```math
p\notin[0,1]
```

or

```math
|c|^2>p(1-p).
```

A runtime must reject invalid construction rather than silently reinterpret it as another state.

### 6.2 Probability Boundaries

At

```math
p=0
\quad\text{or}\quad
p=1,
```

positive semidefiniteness forces

```math
c=0.
```

The normalized disposition is defined by convention as

```math
d=0.
```

### 6.3 APPEND Degeneracy

At

```math
p_C\in\{0,1\},
```

`APPEND` produces a degenerate internal distribution concentrated at

```math
d_C=0.
```

When $0<p_C<1$ and

```math
\sigma_C=0,
```

the internal distribution is concentrated at

```math
d_C=m_C.
```

### 6.4 Invalid TRANSFORM Output

If a transform produces a value that violates the `STATE` invariants, that rule is not a valid Lana transform for the input in question. A conforming runtime must reject or trap the result rather than expose it as a valid `STATE`.

### 6.5 Invalid Operation Types

Core operations are defined only over the domains declared in Sections 1 and 5. Unsupported type combinations are type errors or runtime errors. No conversion is permitted unless it is explicitly defined in this document, such as the degenerate embedding $\eta$.

### 6.6 Numerical Failure

The mathematical semantics use exact real and complex arithmetic. Finite-precision approximation does not change mathematical validity; implementation tolerances and required rejection behavior are specified in `docs/authority/SPEC.md`.

## 7. Implementation boundary

The mathematical definitions above use exact arithmetic. The runtime
representation, floating-point tolerance, stochastic execution, and observable
error behavior are specified in `docs/authority/SPEC.md` and `docs/authority/VM.md`. The bytecode
encoding and version compatibility are specified in `docs/authority/BYTECODE.md`.

## 8. Post-freeze mathematical extensions

Sections 1-6 remain the frozen core. The following extensions are also current
mathematical definitions. Source availability and observable errors remain in
`docs/authority/SPEC.md`.

### 8.1 State operations

For a density operator $\rho$ and $f\in[0,1]$, attenuation is

```math
\operatorname{attenuate}(\rho,f)
=f\rho+(1-f)\operatorname{diag}(\rho).
```

It preserves the diagonal, multiplies every off-diagonal entry by $f$, is the
identity at $f=1$, and equals full neutralization at $f=0$. At $N=1$ this is
$(p,d)\mapsto(p,fd)$.

For density operators $a,b$ and $w\in[0,1]$, convex mixing is

```math
\operatorname{mix}(a,b,w)=wa+(1-w)b.
```

Trace distance is

```math
\operatorname{trace\_distance}(a,b)
=\frac12\lVert a-b\rVert_1,
\qquad
\lVert X\rVert_1=\operatorname{Tr}\!\left(\sqrt{X^\dagger X}\right).
```

It is real, symmetric, lies in $[0,1]$, is zero exactly for equal states, and
obeys the triangle inequality.

### 8.2 Relationship-aware APPEND

For binary events with probabilities $p_A,p_B$, write
$q=P(A\land B)$ and $p_C=P(A\lor B)=p_A+p_B-q$. Define

```math
L=\max(0,p_A+p_B-1),
\qquad
U=\min(p_A,p_B),
\qquad
I=p_Ap_B.
```

The implemented relationship modes choose

```math
\begin{aligned}
q_{\text{independent}}&=I,\\
q_{\text{redundant}}&=(1-r)I+rU, && r\in[0,1),\\
q_{\text{full redundancy}}&=p_A, && p_A=p_B,\\
q_{\text{complementary}}&=(1-k)I+kL, && k\in[0,1].
\end{aligned}
```

Every mode satisfies $L\le q\le U$. The disposition distribution remains the
Section 4 APPEND distribution with its relationship-specific $p_C$.
Synergistic APPEND and distributed-input couplings are undefined.

`std/core.combine(a, b, mode, r)` applies $p_C=p_A+p_B-q$ elementwise to
equal-shape tensors of probabilities in $[0,1]$, for the independent,
redundant, and complementary modes only. It returns the observable
probability tensor, not a distribution over states. Writing
$\min(a,b)=a-\operatorname{relu}(a-b)$ and
$\max(0,a+b-1)=\operatorname{relu}(a+b-1)$, it is a composition of
differentiable tensor operations, so its gradient with respect to $a$, $b$,
and a tensor $r$ follows from theirs; at a tie $a=b$ the minimum's gradient
goes to $a$, and at $a+b=1$ the complementary bound's gradient is zero.

### 8.3 Evidence status and replay

Evidence status is one of

```text
unknown < sampled < modeled < exact < observed.
```

Combining evidence cannot upgrade its weakest input:

```math
\operatorname{status}(e_1\oplus e_2)
=\min(\operatorname{status}(e_1),\operatorname{status}(e_2)).
```

A training step is an approximate derivation: optimization finds a fit, not
the parameters' true value. Trained parameters therefore have status
`modeled`. A gradient of fixed inputs is an exact computation.

Producer and logical time belong to the resulting operation; input producers
and times remain in provenance. A causal link is a declared conditional law,
not a dependency edge or failure cause chain. CPU replay is byte-identical only
for the same backend, platform family, seed, inputs, and Lana version under the
fixed evaluation, numeric, randomness, and iteration rules. Approximate device
replay is limited by the device and precision contract in
`docs/authority/SPEC.md`.

### 8.4 Lazy data and declared correlation

A lazy dataset is a computable function $f:\mathbb N\to X$ with an explicit
materialization bound. The bound limits work, not mathematical cardinality.

`independent(x,y)` declares the product law $\mu_x\otimes\mu_y`; Lana does not
infer independence. For binary `STATE` marginals with probabilities $p_x,p_y$
and declared coefficient $d$, the coefficient form defines

```math
p_{11}=p_xp_y+d\sqrt{p_x(1-p_x)p_y(1-p_y)}.
```

The other cells are $p_{10}=p_x-p_{11}$, $p_{01}=p_y-p_{11}$, and
$p_{00}=1-p_x-p_y+p_{11}$. All four cells must be nonnegative; $|d|\le1$ alone
is not sufficient for arbitrary marginals. The general correlated form is an
explicit finite joint law.

### 8.5 Statistical results

Bootstrap over data $x_1,\ldots,x_n$ and statistic $T$ draws $n$ observations
with replacement for each of $B$ seeded resamples and evaluates
$T(x_1^*,\ldots,x_n^*)$. Its point estimate is $T(x_1,\ldots,x_n)$ and its
95% interval uses the sorted resample results at zero-based indices
$\lfloor0.025B\rfloor$ and $\lfloor0.975B\rfloor$, capped at $B-1$.

For a modeled event with probability $P\in[0,1]$, natural-log surprisal is

```math
\operatorname{surprisal}(P)=-\ln(P).
```

It is measured in nats and is $+\infty$ at $P=0$. A statistical or ML result
retains its method, assumptions, uncertainty, provenance, exactness, and the
sample count and seed when applicable. A surprisal value never authorizes an
effect by itself.

## Appendix A — Canonical Equation Reference

This appendix contains the canonical equations for the Lana 1.0 contract. The
numbered sections are authoritative and include additional definitions for
composition, lifting, errors, and evaluation.

### STATE

```math
\rho=
\begin{pmatrix}
1-p & c \\
c^* & p
\end{pmatrix}
```

```math
0\le p\le1
```

```math
|c|^2\le p(1-p)
```

For $0<p<1$,

```math
d=
\frac{c}{\sqrt{p(1-p)}},
\qquad
|d|\le1.
```

For $p\in\{0,1\}$,

```math
c=0,
\qquad
d=0.
```

### MEASURE

```math
\operatorname{MEASURE}(\rho)
=
\operatorname{Bernoulli}(p).
```

### TRANSFORM

```math
\Phi:\mathcal S\rightarrow\mathcal S.
```

### APPEND

```math
p_C
=
1-(1-p_A)(1-p_B)
```

```math
m_C
=
\frac{d_A+d_B}{2}
```

```math
\sigma_C
=
\frac{|d_A-d_B|}{2}
```

For $0<p_C<1$ and $\sigma_C>0$,

```math
f_C(d)
=
\frac{1}{Z(m_C,\sigma_C)}
\exp\left(
-\frac{|d-m_C|^2}{2\sigma_C^2}
\right),
\qquad
d\in\mathbb D,
```

where

```math
\mathbb D=\{z\in\mathbb C:|z|\le1\}
```

and

```math
Z(m,\sigma)
=
\int_{\mathbb D}
\exp\left(
-\frac{|z-m|^2}{2\sigma^2}
\right)
\,d^2z.
```

```math
\int_{\mathbb D}f_C(d)\,d^2d=1.
```

The degenerate cases are

```math
d_C=
\begin{cases}
m_C, & 0<p_C<1\ \text{and}\ \sigma_C=0, \\
0, & p_C\in\{0,1\}.
\end{cases}
```

For every possible output disposition,

```math
c_C
=
d_C\sqrt{p_C(1-p_C)}.
```

### STATE_DIST

```math
\operatorname{STATE_DIST}
=
\operatorname{Dist}(\mathcal S).
```

## Declared finite forecasts

A forecast is an explicit probability vector over distinct labels, supplied
with a target and future horizon. It is not inferred from an unweighted Possibility. For labels `1,...,K`, probabilities
`p_i ∈ [0,1]` with `Σ_i p_i = 1`, and one observed label `j`, the
multiclass Brier score is

```math
B(p,j) = \sum_{i=1}^{K} (p_i-\mathbf{1}[i=j])^2.
```

Scoring does not alter the forecast or the underlying Information law.
It records an assessment only after the caller supplies the observed
outcome. An absent probability law cannot yield a numerical information
gain or forecast score. An undeclared observation relationship cannot
yield value of information or authorize an action.

## Reactive ordinary Information

For a process-local Information root $I$ with finite support $S_I$, definite
evidence $e$ must satisfy $e \in S_I$ and refines the support to $\{e\}$.
Unweighted Possibility evidence $E$ refines the support to the nonempty
intersection $S_I \cap E$. Observation never adds an alternative. Impossible
evidence fails and publishes no revision.

For an exact pure function $f$ and related uncertain inputs, lifting is the
pointwise image of their declared relationship. Reusing one dependency is
therefore zipped, not independent:

```math
f(I,I)=\{f(x,x):x\in S_I\}.
```

Two distinct dependency identities have no implicit joint law. Their ordinary
binary combination is undefined until a joint or conditional relationship is
declared; the runtime must not substitute $S_A \times S_B$. Exact operations
retain exact status, samples retain sample status, and explicit approximations
retain approximate status.

### Persistent live programs

`live_register(name, I)` names a process-local Information value without
materializing it. Registration preserves the root or derived graph node and
does not observe, resolve, sample, or advance a revision. Names are unique
within one program instance. A host can observe a registered root and read the
current value and provenance of any registered node. A derived node is not an
observation target.

A live program evaluates its top level exactly once. A later observation
replaces the selected root's finite evidence and recomputes only affected pure
descendants, using the ordinary transactional observation rule above. Neither
the top level nor effectful leaves run again. A successful observation publishes
one revision for the root and all affected descendants; an invalid observation
publishes none. Reads, including `measure` and inspection, publish no revision.

Pausing changes when evidence is processed, not its meaning. A finite FIFO
queue records admitted events. Resuming applies them in order; a rejected event
does not prevent a later event. Program instances and their histories exist
only for their host process lifetime; deleting an instance ends its history.
For host JSON evidence, an ordinary value matching exactly one currently
supported alternative selects that retained alternative, including arrays and
maps whose source identity is otherwise significant. The host never creates a
new alternative from structurally equal JSON. Ambiguous matches fail.
