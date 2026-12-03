Explaining Graph Neural Networks with Exact Interactions
========================================================

.. container:: graphshapiq-opening

   .. shapiq-demo:: graphshapiq-explorer
      :fallback: images/hero_graphshapiq_explorer_demo.png
      :alt: The molecule 1,3-dinitrobenzene explained by a GNN predicting whether it is mutagenic: each nitrogen and its two oxygens are joined by red bands, marking the atom pairs that together raise the log-odds the most.

   .. rst-class:: graphshapiq-more

   :ref:`Read the write-up <graphshapiq-sec-summary>`

----

.. role:: graphshapiq-red
.. role:: graphshapiq-blue

.. _graphshapiq-sec-summary:

.. rst-class:: graphshapiq-summary graphshapiq-writeup

Summary
-------

GraphSHAP-IQ :cite:p:`Muschalik.2025` explains a graph neural network's prediction for a single
graph. It decomposes that prediction into attributions for individual nodes and interactions for
groups of nodes up to any chosen *explanation order*, spanning single-node Shapley values through
the full Möbius decomposition. Computing exact interactions normally requires evaluating the model
on all :math:`2^n` subsets of :math:`n` nodes, which quickly hits an exponential wall. **Because
message passing is local and standard readouts are linear, only subsets that fit inside some
node's receptive field can interact. Exact computation therefore drops from exponential to at most
linear in graph size.**

This page walks through GraphSHAP-IQ step by step on the seven molecules of the explorer above. It
motivates why graph substructures call for interactions, introduces the graph game and SI-Graph,
shows visually why distant interactions vanish (cutting indigo from 1,048,576 model calls to
37,888, and cholesterol from 268 million to 129,664), checks exactness and scaling on real
benchmarks, shows what the interactions reveal about the demo's molecules, and walks through
explaining your own PyTorch Geometric models with ``shapiq``.

.. _graphshapiq-sec-introduction:

Introduction
------------

Graphs are the natural language for structured domains where relationships matter as much as
individual entities, from molecules in drug discovery :cite:p:`Gilmer.2017` to infrastructure
networks and interacting physical systems. Graph neural networks (GNNs) learn directly on this
relational structure by passing messages along edges, achieving strong accuracy on graph-level
prediction tasks. Yet their internal reasoning remains opaque, which becomes a real barrier when a
model flags a candidate drug as mutagenic or guides decisions in a safety-critical system.

Standard game-theoretic explanations such as Shapley values
:cite:p:`Shapley.1951,Lundberg.2017,Covert.2021` assign one importance score to each node. On
graphs, that single-node view misses the point: molecular and structural properties rarely reside in
isolated atoms, but emerge from *substructures* such as functional groups, rings, and spatial
arrangements of multiple nodes acting together. Shapley interactions
:cite:p:`Grabisch.1999,Bordt.2023` bridge this gap conceptually by attributing credit to groups of
nodes of any size. In practice, however, exact computation demands evaluating the model on all
:math:`2^n` subsets of :math:`n` nodes (over a billion calls for a 30-atom molecule), forcing prior
GNN explainers to fall back on noisy coalition sampling or heuristic subgraph search.

**GraphSHAP-IQ** :cite:p:`Muschalik.2025` removes this barrier through a model-specific shift. By
exploiting the locality of message passing together with standard linear readouts, it computes
**exact** Shapley interactions of any order at a tiny fraction of the brute-force cost. It plays the
same exact, model-specific role for GNNs that TreeSHAP :cite:p:`Lundberg.2020,Muschalik.2024a`
plays for tree ensembles.

.. _graphshapiq-sec-background:

Background
----------

This section sets the stage for GraphSHAP-IQ: how graph neural networks turn a molecule into a
prediction, why molecular substructures make single-node explanations incomplete, and where
existing graph explainers fall short.

.. _graphshapiq-sec-gnn:

Graph Neural Networks in a Nutshell
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A graph :math:`g = (V, E)` consists of a set :math:`V` of :math:`n` *nodes* carrying input features
together with *edges* :math:`E` that record how those nodes connect. For a molecule, heavy atoms
form the nodes (labeled by element) and chemical bonds form undirected edges. Unlike tabular rows or
fixed-size images, graphs vary in size from one input to the next and carry no canonical node
ordering: numbering the atoms of a benzene ring clockwise or counterclockwise describes the exact
same molecule, so a graph-level model must produce the same prediction regardless of how its nodes
are indexed.

Message-passing GNNs solve this in two stages (:shapiq-figure:`pipeline`). First, a stack of
*message-passing layers* updates every node's representation iteratively. At each layer, every node
gathers messages from its immediate neighbors and combines them with its own state, which is the
shared foundation of GCN :cite:p:`Kipf.2017`, GAT :cite:p:`Velickovic.2018`, and GIN
:cite:p:`Xu.2019`. Because each layer reaches one bond farther along the graph, after :math:`\ell`
layers every node's embedding summarizes its :math:`\ell`-hop local neighborhood (its *receptive
field*). Second, a permutation-invariant *global pooling* step aggregates all final node embeddings
into a single graph-level vector (for example, by summing or averaging them), and an *output layer*
maps that vector to the prediction.

The explorer above runs three 3-layer GINs (:math:`\ell = 3`), each using sum pooling and a single
linear readout: two trained on B-XAIC :cite:p:`Proszewska.2025` to detect an *indole* or a
pan-assay interference compound (*PAINS*) :cite:p:`Baell.2010`, and one trained on Mutagenicity
:cite:p:`Kazius.2005,Morris.2020`. Heavy atoms serve as the nodes (represented by one-hot element
features, with hydrogens omitted), and chemical bonds form undirected edges. Click any atom in
:shapiq-figure:`pipeline` to trace its expanding receptive field and live embedding vector hop by
hop from the 11-dimensional element input through three 32-dimensional hidden layers, then follow
how sum pooling collapses the :math:`n \times 32` matrix of final atom embeddings into a single
32-dimensional graph vector and the linear readout maps it to the prediction.

.. shapiq-demo-figure:: graphshapiq-explorer pipeline
   :alt: A two-row diagram of the 3-layer GNN on the selected molecule. The top row steps from Input (11 element dimensions) through Layer 1, Layer 2, and Layer 3 (32 hidden dimensions each): clicking any atom highlights its expanding amber receptive field from 0 to 3 hops alongside a signed embedding barcode with labeled axes and its leading numeric values. A flow connector drops from Layer 3 into the bottom readout row, where the n-by-32 matrix of all n final atom embeddings (with the clicked atom's row highlighted) passes through Sum pooling to collapse the n rows into a single 32-dimensional graph embedding vector (shown with its barcode and leading values) and then through a Linear readout to the scalar log-odds and probability.

   **From a molecule to a prediction.** Top row: clicking any atom traces its amber receptive field
   from 0 to 3 hops across Input (11 element dimensions) through Layer 1, Layer 2, and Layer 3 (32
   hidden dimensions each), updating its signed embedding barcode (with labeled axes) and leading
   numeric values live. Bottom row: all :math:`n` final atom embeddings form an :math:`n \times 32`
   matrix with the clicked atom's row highlighted; **Sum pooling** collapses the :math:`n` rows into
   a single 32-dimensional graph embedding vector, and a **Linear readout** maps it to the scalar
   log-odds and probability.

Throughout this page, we explain the GNN's **log-odds** (the *yes* logit minus the *no* logit),
rather than its raw probability. For 1,3-dinitrobenzene, the mutagenicity GIN outputs log-odds of
3.98, corresponding to a 98.2% probability. Working in log-odds has three advantages: it stays
strictly linear in the pooled node embeddings (preserving GraphSHAP-IQ's exactness), it is
symmetric around zero (50% probability), and its sign remains directly informative even when the
model answers *no*. Notice, however, that even though sum pooling and the linear readout add up one
contribution per final node embedding, those per-node terms are **not** valid atom attributions:
after three layers of message passing, every atom's final embedding already mixes information from
every atom within three bonds, blending its own effect with that of its neighborhood.

.. _graphshapiq-sec-interactions:

Why Substructures Require Interactions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Molecular properties rarely live on isolated atoms. They emerge from *substructures*: a nitro group
(:math:`-\text{NO}_2`) for mutagenicity :cite:p:`Kazius.2005`, fused aromatic rings for indole, or
adjacent hydroxy groups for catechol. Because a GNN passes messages across bonds, what a single
atom adds to the prediction depends strongly on which neighboring atoms are present beside it.

:shapiq-figure:`nitro` tests this directly on the trained GNN by unmasking the strongest interacting
pair one atom at a time versus together.

.. shapiq-demo-figure:: graphshapiq-explorer nitro
   :alt: Two bar charts on a shared axis for the atom pair with the strongest 2-SII. The first chart keeps all other atoms masked and compares the log-odds shift of adding the first atom, the second atom, both together, the resulting surplus (which equals the pair's Möbius interaction), and the exact Möbius interaction from GraphSHAP-IQ. The second chart averages the same shifts over 256 random maskings of the remaining atoms and compares the average surplus with the exact 2-SII from GraphSHAP-IQ.

   **Measuring an interaction directly on the GNN.** Log-odds shifts when the two atoms with the
   strongest 2-SII are unmasked alone or together, first against an all-masked background and then
   averaged over 256 random maskings of the remaining atoms. The interaction is the surplus beyond
   the sum of the two individual shifts: against an all-masked background it equals the pair's
   Möbius interaction, while averaged over random backgrounds it estimates 2-SII.

An **interaction** is the surplus two nodes produce together beyond the sum of what each produces
alone. On 1,3-dinitrobenzene, against an all-masked background, unmasking a nitro nitrogen alone
shifts the log-odds by +0.03 and its oxygen alone by −0.97, yet unmasking *both* shifts them by
+1.85, for a synergy of **+2.79**.

That surplus, however, is not fixed in stone: it depends on which other atoms are present in the
surrounding background (and in a different molecular context, the very same pair of elements can
even flip sign). Evaluating the pair only against an all-masked molecule captures a single extreme
context (yielding the pair's raw Möbius interaction), whereas averaging its surplus across random
backgrounds of varying sizes summarizes how strongly the pair cooperates across all partial views of
the molecule. On 1,3-dinitrobenzene, averaging over 256 random backgrounds of the remaining atoms
gives a mean synergy of +1.86 (standard error 0.04), closely tracking the exact 2-SII of +1.83.

Shapley values cannot express this cooperation at all. Forced to fold every group surplus back onto
individual atoms, they divide the N–O synergy between the two partners. For each oxygen, its
negative standalone effect cancels almost all of its share of the synergy, leaving a Shapley value
of only +0.07 while each nitrogen receives +1.86. Read at face value, those single-node scores make
the oxygens look irrelevant, even though masking all four plunges the log-odds from 3.98 to 0.93.
The oxygens are essential, *but only alongside their nitrogen*.

.. _graphshapiq-sec-related:

Related Work and Its Limits
~~~~~~~~~~~~~~~~~~~~~~~~~~~

**GNN explainers.** Most local GNN explainers, including GNNExplainer :cite:p:`Ying.2019`,
PGExplainer :cite:p:`Luo.2020`, and SubgraphX :cite:p:`Yuan.2021`, return a single highlighted
subgraph rather than an additive decomposition, while :cite:t:`Pope.2019` adapt gradient
attributions to GCNs. Highlighting a subgraph points to *where* the model looks, but it cannot
quantify how individual nodes and groups add up to the prediction, nor cleanly separate positive
evidence from negative counter-evidence (such as an atom pair that vetoes a match). Game-theoretic
graph methods move closer but remain approximate or incomplete: GraphSVX :cite:p:`Duval.2021`
approximates single-node Shapley values, SubgraphX, GStarX :cite:p:`Zhang.2022`, and SAME
:cite:p:`Ye.2023` use Shapley-inspired heuristics to rank candidate subgraphs, and :cite:t:`Bui.2024`
sample pairwise interactions to guide subgraph search. None decomposes a GNN's prediction *exactly*
into additive node and group contributions.

**General Shapley methods.** Model-agnostic estimators such as KernelSHAP :cite:p:`Lundberg.2017`,
SHAP-IQ :cite:p:`Fumagalli.2023`, SVARM-IQ :cite:p:`Kolpaczki.2024a`, and KernelSHAP-IQ
:cite:p:`Fumagalli.2024` apply to any black-box model by sampling coalitions, trading exactness for
estimation variance. L-Shapley :cite:p:`Chen.2019` exploits graph locality by restricting a node's
coalitions to its own :math:`\ell`-hop neighborhood. That shortcut is exact when explaining a
*single node's* embedding, because outside nodes never reach it. It fails for *graph-level*
predictions, however, where an atom contributes not only through its own final embedding but also
inside every neighbor's receptive field that contains it, creating interactions across shared
receptive fields up to :math:`2\ell` hops apart :cite:p:`Muschalik.2025`. Until GraphSHAP-IQ, exact
any-order Shapley interactions existed only for structured tabular models such as tree ensembles
:cite:p:`Lundberg.2020,Muschalik.2024a`.

.. _graphshapiq-sec-method:

Shapley Interactions for Graph Neural Networks
----------------------------------------------

Explaining a graph prediction with game theory takes two ingredients: a cooperative game that
defines what the GNN predicts when subsets of nodes are masked, and an interaction index that
summarizes that game at a chosen level of detail.

.. _graphshapiq-sec-game:

The GNN-Induced Graph Game
~~~~~~~~~~~~~~~~~~~~~~~~~~

To explain a graph prediction with game theory, GraphSHAP-IQ treats the :math:`n` nodes :math:`N`
as players in a cooperative *graph game* :math:`\nu_g`. For any subset (coalition) :math:`T
\subseteq N` of active nodes, active nodes keep their original feature vectors while absent nodes
are replaced by a fixed baseline vector, and :math:`\nu_g(T)` records the resulting GNN prediction
(corresponding to Baseline Shapley :cite:p:`Sundararajan.2020a`). Crucially, all edges stay intact:
instead of deleting atoms and shattering the molecule into disconnected fragments, feature masking
preserves the molecular skeleton so message passing follows the exact same paths and isolates what
the atom identities contribute. Under the hood, each node :math:`i`'s final embedding (projected
through the linear readout) defines its own local *node game* :math:`\nu_i(T)`, and global pooling
combines those :math:`n` local node games into the overall graph game :math:`\nu_g(T)`.

Because the demo's GINs output *yes* and *no* logits linearly, their difference (log-odds) remains
linear in the pooled node embeddings. All exact guarantees therefore carry over unchanged, and
signs keep a consistent meaning even when the GNN answers *no*. While the paper suggests using the
graph's own mean node features as the baseline, the explorer uses each GNN's training-set mean so
every molecule, including molecules you build yourself, is measured against the same reference.

Try clicking individual atoms in the fourth card of :shapiq-figure:`maskings` to mask or unmask
them and watch the GNN's log-odds respond live.

.. shapiq-demo-figure:: graphshapiq-explorer maskings
   :alt: Four copies of the molecule with the probability and log-odds predicted by the GNN for each: three presets (all atoms unmasked, all atoms masked, and a key substructure masked) plus a fourth live interactive card where clicking any atom masks or unmasks it and updates the GNN prediction in real time. Masked atoms are drawn in gray.

   **Coalitions of the graph game.** The GNN's prediction with all atoms active, all atoms masked
   to the baseline (*No atoms*), a key substructure masked, and an interactive card where you can
   click any atom to toggle its mask and evaluate :math:`\nu_g(T)` live. Bonds always stay intact.

An :math:`n`-node graph has :math:`2^n` coalitions (4,096 for 1,3-dinitrobenzene). All atoms yield
log-odds 3.98 (98.2%), masking every atom gives the baseline 0.18 (54.4%), and masking both nitro
groups drops the prediction to −0.28 (43.0%).

.. _graphshapiq-sec-orders:

From Shapley Values to Möbius Interactions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Inspecting thousands of raw coalition payouts is impossible; we want a concise decomposition at a
chosen level of detail. GraphSHAP-IQ builds on the **Möbius decomposition**
:cite:p:`Harsanyi.1963,Rota.1964`, which uniquely splits any cooperative game :math:`\nu` into pure
subset contributions :math:`m(S)`:

.. math::
   :label: graphshapiq-mi

   \nu(T) = \sum_{S \subseteq T} m(S)

Read from the bottom up, :eq:`graphshapiq-mi` builds any coalition's prediction piece by piece:
start from the all-masked baseline :math:`m(\emptyset)`, add each single atom's standalone effect,
then add every pairwise surprise beyond what the two atoms achieve alone (like the +2.79 N–O
surplus in :shapiq-figure:`nitro`), then every 3-atom surprise beyond all smaller subsets, and so on
up to the full coalition. Each **Möbius interaction** :math:`m(S)` is the exact additive effect that
appears *only* when every node in :math:`S` is present and cannot be credited to any smaller subset.
Conversely, every :math:`m(S)` is uniquely recovered from the coalition payouts :math:`\nu(T)` for
:math:`T \subseteq S` via inclusion–exclusion.

From :math:`m`, we obtain a whole spectrum of explanations indexed by an *explanation order*
:math:`k` (see :doc:`../../introduction/how-much-explained` for an interactive walk-through of the
full combinatorial hierarchy):

- **Order** :math:`k = 1` **(Shapley values):** smears every group surprise :math:`m(S)` equally
  across its participating nodes, returning one score per atom. This view is compact, but unable to
  distinguish standalone effects from group synergies.
- **Order** :math:`k = n` **(Möbius interactions):** keeps every subset's exact contribution
  separate without loss. This view is complete, but hard to read when thousands of high-order terms
  are active.
- **Intermediate orders (**\ :math:`k`\ **-SII)** :cite:p:`Lundberg.2020,Bordt.2023`\ **:** strikes
  the balance between readability and efficiency by keeping all interactions up to size :math:`k`
  explicit and recursively folding higher-order surprises down into lower orders, so every
  explanation stays readable while still summing *exactly* to the prediction gap
  :math:`\nu_g(N) - \nu_g(\emptyset)`.

Crucially, *every* Shapley interaction index is a fixed linear combination of the Möbius
interactions. Once :math:`m_g` is known, exact explanations of any order follow with zero
additional GNN calls. GraphSHAP-IQ draws these scores directly on top of the graph as an
**SI-Graph**:

.. shapiq-definition:: SI-Graph
   :name: graphshapiq-def-si-graph

   An **SI-Graph** overlays any order-:math:`k` Shapley interaction explanation onto the input
   graph: each node carries its individual attribution, and each group of 2 to :math:`k` nodes
   carries a hyperedge weighted by its interaction score.

The explorer and figures on this page display :math:`k`-SII explanations (reducing to Shapley
values at :math:`k = 1` and Möbius interactions at :math:`k = n`). Move the order slider in
:shapiq-figure:`order` from order 1 up to :math:`n`. Higher orders display the largest terms when
capped for readability, yet efficiency guarantees that all terms always sum to the exact same
total: 3.8052 (= 3.9826 − 0.1774) on 1,3-dinitrobenzene, whether spread across 12 Shapley values,
78 order-2 terms, or 4,095 Möbius terms.

.. shapiq-demo-figure:: graphshapiq-explorer order
   :alt: The SI-Graph of the molecule drawn on its atoms and bonds, with a slider choosing explanation order 1, 2, 3, 4, or n (Möbius). At order 1 only atoms carry halos; at higher orders hyperedges connect interacting groups of atoms, noting when only the top interactions are shown. A readout confirms that all contributions sum to the same total at every order.

   **Adjusting the explanation order.** The SI-Graph of the selected molecule for orders 1 to 4
   (:math:`k`-SII) and the full Möbius decomposition (:math:`n`). :graphshapiq-red:`Red` raises
   log-odds and :graphshapiq-blue:`blue` lowers them. When many groups are active, the stage notes
   how many top interactions are displayed, while the total always matches the exact prediction
   gap.

.. _graphshapiq-sec-interpretation:

Interpreting the SI-Graph
-------------------------

On an SI-Graph, :graphshapiq-red:`red` halos and bands push the log-odds up while
:graphshapiq-blue:`blue` ones pull them down.

One subtlety is essential whenever :math:`k \geq 2`: **a node's halo is no longer its Shapley
value.** At order 1, an atom's halo bundles its standalone effect together with its share of every
group synergy it participates in. Once order :math:`k \geq 2` pulls interactions of size 2 through
:math:`k` out onto hyperedges, the node's halo shrinks to its *residual* attribution: what remains
for that atom on its own once those group effects are accounted for. On 1,3-dinitrobenzene, each
nitrogen's Shapley value is +1.86; switch to order 2 and its residual node halo drops to +0.15, each
oxygen flips from +0.07 to −0.70, and each N–O pair carries a strong +1.83 hyperedge. Read together,
the halos and bands tell the whole story: alone, oxygen pushes *away* from mutagenicity, and it is
the N–O bond that drives the positive prediction.

**Same atoms, different arrangement.** Pairwise interactions also prove that an explanation captures
*where* atoms sit in the molecular graph, not merely *which* elements are present.
:shapiq-figure:`arrangement` compares catechol, resorcinol, and hydroquinone, three isomers built
from the exact same eight heavy atoms (a benzene ring with two hydroxy groups) placed adjacent
(ortho), one carbon apart (meta), or opposite (para). Element composition alone cannot tell them
apart, yet the PAINS GNN predicts 99.8% for catechol (a classic PAINS motif :cite:p:`Baell.2010`),
10.9% for resorcinol, and 25.2% for hydroquinone. Framing the oxygen pair exposes the
geometry-sensitive mechanism: the O–O interaction is **+1.12** when adjacent in catechol, flipping
to **−0.43** in resorcinol and **−0.15** in hydroquinone. In catechol, the two ring carbons bearing
those oxygens also cooperate strongly (+1.82) while their residual node halos turn negative (−2.48
each), confirming that the model fires on the adjacent catechol arrangement rather than on isolated
atoms.

.. shapiq-demo-figure:: graphshapiq-explorer arrangement
   :alt: Three benzene-ring isomers side by side (catechol, resorcinol, and hydroquinone) with their PAINS GNN probabilities (99.8%, 10.9%, and 25.2%) and order-2 SI-Graphs. The interaction between the two oxygen atoms is framed while all other groups are faded: it is red (+1.12) in catechol and blue (−0.43 and −0.15) in resorcinol and hydroquinone.

   **Same atoms, different arrangement.** PAINS GNN predictions and order-2 SI-Graphs for catechol,
   resorcinol, and hydroquinone, three isomers sharing the exact same eight heavy atoms. Framing the
   oxygen pair reveals the sign flip (+1.12 vs. −0.43 and −0.15) separating catechol from its
   isomers.

.. _graphshapiq-sec-computation:

Computing Exact Interactions with GraphSHAP-IQ
----------------------------------------------

By :eq:`graphshapiq-mi`, computing exact Möbius interactions appears to require evaluating all
:math:`2^n` coalitions. GraphSHAP-IQ sidesteps this exponential barrier by showing that almost all
Möbius interactions in a message-passing GNN are **zero by construction**.

.. _graphshapiq-sec-receptive-fields:

Receptive Fields and Node Game Invariance
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each message-passing layer sends information across a single edge. After :math:`\ell` layers, node
:math:`i`'s embedding can depend only on nodes within its :math:`\ell`-hop *receptive field*
:math:`\mathcal{N}_i^{(\ell)}` (every node at shortest-path distance at most :math:`\ell` from
:math:`i`). Masking or unmasking any atom outside :math:`\mathcal{N}_i^{(\ell)}` leaves node
:math:`i`'s embedding unchanged, a property called *node game invariance* :cite:p:`Muschalik.2025`:

.. math::
   :label: graphshapiq-invariance

   \nu_i(T) = \nu_i(T \cap \mathcal{N}_i^{(\ell)})

This holds for *any* message-passing update rule (GCN, GAT, GIN, or custom layers). Click atoms and
adjust the layer slider below to inspect receptive fields across molecules: **solid amber** marks
the selected atom's :math:`\ell`-hop receptive field, while **dashed rings** mark atoms up to
:math:`2\ell` hops away that can still interact with it through a shared neighbor midway between
them. On cholesterol (28 heavy atoms), even at 3 layers the largest receptive field covers only 16
atoms; no node ever sees the whole molecule.

.. shapiq-demo:: graphshapiq-exact
   :anchor: receptive-fields

.. _graphshapiq-sec-sparsity:

Sparse Möbius Interactions
~~~~~~~~~~~~~~~~~~~~~~~~~~

Node game invariance governs each node's embedding individually. Lifting it to the graph-level
prediction requires one standard architectural condition :cite:p:`Xu.2019`:

.. shapiq-definition:: Linear Readout
   :name: graphshapiq-def-architecture

   Global pooling combines the final node embeddings linearly (such as sum or mean pooling), and
   the output layer is a single linear map to the prediction.

The proof follows in three visual steps, illustrated on a 6-node chain in
:shapiq-figure:`mechanism`:

1. **Local node games (left panel).** By node game invariance :eq:`graphshapiq-invariance`, masking
   or unmasking a node outside :math:`\mathcal{N}_i^{(\ell)}` never changes node :math:`i`'s
   embedding. Whenever a subset :math:`S` contains such an outside node, the inclusion–exclusion
   alternating sum pairs each sub-coalition with and without it. Those paired terms have identical
   payouts with opposite signs and cancel identically to zero, so :math:`S`'s Möbius interaction
   inside node game :math:`\nu_i` vanishes.
2. **Linear pooling unions receptive fields (middle panel).** Under
   :shapiq-statement:`graphshapiq-def-architecture`, the graph game :math:`\nu_g` is a linear
   combination of the node games :math:`\nu_i`. Because the Möbius transform is linear, every
   subset that vanishes in *every* node game vanishes in the graph game too
   :cite:p:`Muschalik.2025`:

   .. math::
      :label: graphshapiq-sparsity

      m_g(S) = 0 \quad \text{for all } S \notin \mathcal{I} := \bigcup_{i \in N} \mathcal{P}(\mathcal{N}_i^{(\ell)})

   In plain words: **a group of nodes can have a non-zero Möbius interaction only if some single
   node's** :math:`\ell`\ **-hop receptive field contains all of them.** Two nodes up to
   :math:`2\ell` hops apart can still interact via a bridge node midway between them (shown by the
   dashed rings in the receptive-field explorer above, which is why L-Shapley's single-neighborhood
   view misses graph-level interactions), while any wider group is guaranteed to have
   :math:`m_g(S) = 0`.
3. **Non-linear readouts break sparsity (right panel).** Replacing the linear readout with a
   non-linear MLP couples distant node embeddings *after* pooling, creating non-zero interactions
   between nodes that never shared a receptive field.

.. shapiq-demo-figure:: graphshapiq-explorer mechanism
   :alt: A three-panel visual schematic on a 6-node chain with a 1-layer GNN. Panel 1 shows local node games restricted to each node's 1-hop receptive field. Panel 2 shows linear pooling taking the union of receptive fields so nodes up to 2 hops apart interact through a bridge node while distant nodes have zero Möbius interaction. Panel 3 shows a non-linear MLP readout coupling distant nodes and breaking sparsity.

   **Why local message passing plus a linear readout yields sparse interactions.** A 1-layer GNN on
   a 6-node chain: (left) each node game sees only its 1-hop receptive field; (middle) linear
   pooling unions those fields, allowing interactions up to :math:`2\ell` hops via a shared bridge
   node while forcing :math:`m_g(S) = 0` for distant subsets; (right) a non-linear MLP readout
   couples distant nodes and breaks sparsity.

:shapiq-figure:`sparsity` verifies :eq:`graphshapiq-sparsity` by brute-forcing all :math:`2^n`
Möbius interactions of the demo GNNs, starting on **indigo** (20 atoms) where 1,010,688 of the
1,048,576 subsets lie outside :math:`\mathcal{I}`. Evaluated in float64, their largest magnitude is
:math:`6 \times 10^{-13}`, pure floating-point round-off (0.0004 in the demo's float32), whereas
interactions inside :math:`\mathcal{I}` reach 9.13. On compact molecules like 1,3-dinitrobenzene,
3-hop neighborhoods already cover every atom, so :math:`\mathcal{I}` spans the whole graph.

.. shapiq-demo-figure:: graphshapiq-explorer sparsity
   :alt: A scatter plot of all 2 to the n Möbius interactions against coalition size on a logarithmic magnitude axis, defaulting to indigo. Sets inside I reach magnitudes above 1, while sets outside I sit near floating-point zero, far below a dashed line marking float32 rounding noise.

   **Möbius interactions vanish outside the receptive fields.** All :math:`2^n` Möbius interactions
   (defaulting to indigo), computed by brute force in float64 and plotted by coalition size.
   Subsets inside :math:`\mathcal{I}` carry the entire signal, while subsets outside sit at
   floating-point zero below the float32 rounding floor.

.. _graphshapiq-sec-complexity:

Algorithm and Complexity
~~~~~~~~~~~~~~~~~~~~~~~~

The collection :math:`\mathcal{I}` is *downward-closed*: computing :math:`m_g(S)` by
inclusion–exclusion needs only the payouts of subsets :math:`T \subseteq S`, and every subset of a
receptive field still lies inside that same receptive field, so :math:`T \in \mathcal{I}`
automatically. Computing exact Möbius interactions for every :math:`S \in \mathcal{I}` therefore
never touches a single coalition outside :math:`\mathcal{I}`. Exact Möbius interactions, and hence
exact Shapley interactions of *any* order :math:`k`, require only :math:`\vert \mathcal{I} \vert`
model calls :cite:p:`Muschalik.2025`:

.. math::
   :label: graphshapiq-complexity

   \vert \mathcal{I} \vert \leq \sum_{i \in N} 2^{\vert \mathcal{N}_i^{(\ell)} \vert}
   \leq n \cdot 2^{n_{\max}^{(\ell)}}

where :math:`n_{\max}^{(\ell)}` is the largest :math:`\ell`-hop receptive field size (controlled by
the graph's maximum degree and GNN depth :math:`\ell`). **Exact complexity scales at most linearly
with the number of nodes** :math:`n`, remaining exponential only in local neighborhood size.

:shapiq-figure:`algorithm` shows how GraphSHAP-IQ turns this into a four-line procedure: compared
with brute-force exact computation, **only line 1 changes**. Once lines 2 and 3 compute the exact
Möbius interactions from those :math:`\vert \mathcal{I} \vert` evaluations, line 4 converts them
into any order-:math:`k` Shapley interaction index by linear arithmetic alone, so raising the
explanation order :math:`k` requires zero additional GNN calls. Drag the depth and order sliders on
indigo to watch the live call ledger update.

.. shapiq-demo-figure:: graphshapiq-explorer algorithm
   :alt: Algorithm 1 of GraphSHAP-IQ displayed as a diff against brute-force exact computation, defaulting to indigo, with sliders for GNN layers and SI order beside a drawing of the molecule's largest receptive field. Line 1 of brute force (all subsets of N) is struck out and replaced by GraphSHAP-IQ's union of receptive-field power sets. Two ledger columns compare the exact counts of sets, model calls, Möbius interactions, and Shapley interactions for each line, with a bar showing the fraction of calls saved.

   **Algorithm 1 versus brute-force computation.** Only line 1 changes from brute-force enumeration
   of all :math:`2^n` coalitions (defaulting to indigo). Vary GNN depth :math:`\ell` and order
   :math:`k` to see exact counts at every step. The counts depend purely on graph topology, so
   :math:`\ell \neq 3` needs no trained GNN.

   .. container:: graphshapiq-algorithm-lines

      **Algorithm 1** (GraphSHAP-IQ). **Require:** Graph :math:`g = (V, E, \mathbf{X})`,
      :math:`\ell`-Layer GNN :math:`f_g`, SI order :math:`k`.

      1. :math:`\mathcal{I} \leftarrow \bigcup_{i \in N} \mathcal{P}(\mathcal{N}_i^{(\ell)})`
      2. :math:`\nu_g \leftarrow [f_g(\mathbf{X}^{(T)})]_{T \in \mathcal{I}}`
      3. :math:`m_g \leftarrow [\texttt{MI}(\nu_g, S)]_{S \in \mathcal{I}}`
      4. :math:`\Phi_k \leftarrow \texttt{MItoSI}(m_g, k)`

      **Return:** MIs :math:`m_g`, SIs :math:`\Phi_k`.

:shapiq-figure:`complexity` compares :math:`\vert \mathcal{I} \vert` against :math:`2^n` across all
eleven molecules on this page. On indigo (20 atoms), GraphSHAP-IQ needs 128, 2,366, 37,888, and
458,752 calls for 1 to 4 layers instead of 1,048,576; on cholesterol (28 atoms), it needs 5,509
calls at 2 layers and 129,664 at 3 layers, down from 268,435,456.

.. shapiq-demo-figure:: graphshapiq-explorer complexity
   :alt: Log-scale chart of required model calls against number of atoms for the seven explorer molecules (filled dots) and four receptive-field molecules (rings), defaulting to indigo. A dashed line marks 2 to the n; a slider adjusts the number of GNN layers from 1 to 4, and a dotted line highlights the reduction for the selected molecule.

   **Model calls compared to** :math:`2^n`\ **.** Exact evaluation budgets :math:`\vert \mathcal{I}
   \vert` for the seven explorer molecules (dots) and four receptive-field molecules (rings) across
   1 to 4 GNN layers (defaulting to indigo). The dashed curve marks brute force (:math:`2^n`).

.. _graphshapiq-sec-evaluation:

Evaluation
----------

Because exact Shapley interactions are faithful to the graph game by construction, evaluation
focuses on verifying exactness empirically and measuring how much computation GraphSHAP-IQ saves on
real graphs.

**Exactness verification.** Brute-forcing all :math:`2^n` coalitions across the seven demo
molecules confirms exact agreement with brute force on :math:`\mathcal{I}`, while every subset
outside :math:`\mathcal{I}` exhibits only floating-point round-off (as shown for indigo in
:shapiq-figure:`sparsity`). On the three most compact molecules (1,3-dinitrobenzene, benzimidazole,
and aspirin), three layers already span the full graph, so :math:`\mathcal{I}` contains all
:math:`2^n` coalitions.

**Exact savings and runtime at scale.** Across the 4,337 graphs of Mutagenicity (averaging 30.3
nodes), GraphSHAP-IQ cuts exact model calls by roughly :math:`10^5\times` for 1-layer,
:math:`10^4\times` for 2-layer, and :math:`10^2\times` for 3-layer GNNs :cite:p:`Muschalik.2025`.
Graphs exceeding 100 nodes (:math:`2^n > 10^{30}`) often become exact in fewer than :math:`10^5`
calls at 1–2 layers. On 20–40 atom Mutagenicity molecules with a 2-layer GCN, exact GraphSHAP-IQ
averages ~2 seconds, with runtime barely changing as explanation order :math:`k` grows.

.. _graphshapiq-sec-insights:

What the Interactions Reveal
----------------------------

Flip the toggle in :shapiq-figure:`stories` between **Shapley values (order 1)** and **Order 2
(2-SII)** to see three concrete mechanisms that single-node scores hide.

.. shapiq-demo-figure:: graphshapiq-explorer stories
   :alt: Three molecules side by side: 1,3-dinitrobenzene (Mutagenic, 98.2%), benzimidazole (Indole, 3.5%), and indigo (Indole, 96.6%), with a toggle switching between Shapley values (order 1) and order-2 interactions (2-SII). Switching to order 2 reveals positive N–O pairs in 1,3-dinitrobenzene, a negative N–N veto in benzimidazole, and negative N–O counter-evidence in indigo.

   **Three stories revealed by moving from order 1 to order 2.** Toggle between **Shapley values
   (order 1)** and **Order 2 (2-SII)** across 1,3-dinitrobenzene (Mutagenic, 98.2%), benzimidazole
   (Indole, 3.5%), and indigo (Indole, 96.6%).

- **Pairs expose functional groups (1,3-dinitrobenzene, Mutagenic, 98.2%).** Order 1 credits
  almost everything to the nitrogens (+1.86 vs. +0.07 for oxygens). Switch to order 2, and the N–O
  pairs (+1.83 in 2-SII; +2.79 Möbius) emerge as the true drivers, matching the nitro signature
  :cite:t:`Muschalik.2025` observe on a 30-atom molecule with a 2-layer GCN.
- **Negative interactions veto look-alikes (benzimidazole, Indole, 3.5%).** Benzimidazole replaces
  one ring carbon of an indole with a second nitrogen, and the *Indole* GNN rejects it. Order 1
  gives each nitrogen −0.85; order 2 reveals why: each nitrogen alone looks strongly indole-like
  (+4.12), while their pairwise interaction (**−3.35**) vetoes the match.
- **Interactions diagnose GNN blind spots (indigo, Indole, 96.6%).** Indigo's five-membered rings
  are not aromatic, yet the *Indole* GNN answers *yes*. Order 2 shows the model is not oblivious to
  the carbonyl oxygens (each has a **−3.18** interaction with its ring's nitrogen), yet the
  indole-like ring skeleton wins because the GNN receives atom elements and connectivity without
  bond orders.

**Raw Möbius decompositions cancel massively at high order.** :shapiq-figure:`orders` groups each
molecule's exact Möbius terms by size. Across all seven molecules, terms of size 4 and above exceed
+100 positively and −100 negatively (reaching over ±5,300 on indigo) before canceling to a net
log-odds shift under 17. On serotonin, the largest single Möbius term is a 7-atom indole subset
(+9.96), nearly canceled by an 8-atom subset (−8.53). Flip the toggle in :shapiq-figure:`orders`
from **Möbius (all orders)** to **4-SII** to watch those huge opposing bars collapse into compact,
readable contributions that sum to the exact same net total.

.. shapiq-demo-figure:: graphshapiq-explorer orders
   :alt: Horizontal bars on a symmetric logarithmic scale grouped by molecule, with a toggle between Möbius (all orders) and 4-SII. In Möbius mode, four rows per molecule show interactions of size 1, 2, 3, and 4 or more; red positive bars and blue negative bars of size 4 or more extend past ±100 for every molecule before canceling to the marked net total. Switching to 4-SII collapses those canceling bars into compact sums with the same net total.

   **Exact Möbius interactions versus 4-SII by coalition size.** :graphshapiq-red:`Positive` and
   :graphshapiq-blue:`negative` sums by interaction size across all seven molecules (primary
   question), on a symmetric log axis with dashed lines at ±100 and a marker at the net total.
   Toggle **Möbius (all orders)** and **4-SII** to see how low-order :math:`k`-SII tames the
   cancellation.

.. _graphshapiq-sec-limitations:

Limitations
-----------

- **Linear pooling and readout.** Exact sparsity outside :math:`\mathcal{I}` requires
  :shapiq-statement:`graphshapiq-def-architecture`. As :shapiq-figure:`mechanism` illustrates, a
  non-linear readout such as an MLP couples embeddings across distant receptive fields and breaks
  the exact guarantee :cite:p:`Muschalik.2025`.
- **Dense graphs and deep GNNs.** Exact cost grows exponentially with the largest receptive field
  :math:`n_{\max}^{(\ell)}`. Adding a fourth layer on indigo pushes the budget to 458,752 calls
  (44% of :math:`2^{20}`), and on three of the seven demo molecules three layers already cover the
  whole graph. In ``shapiq``, exact enumeration supports receptive fields up to 62 nodes and warns
  above :math:`2^{25}` maskings; when :math:`\vert \mathcal{I} \vert` becomes infeasible, one falls
  back to sampling-based estimators.
- **Feature masking with a fixed baseline.** Explanations depend on the chosen baseline, and masked
  graphs are out-of-distribution inputs: for the mutagenicity GNN, every masked atom is 73% carbon,
  15% oxygen, and 8% nitrogen. Removing nodes or edges would probe different model behavior.
- **Explaining the model, not the chemistry.** GraphSHAP-IQ is exact for the *GNN*, blind spots
  included. The demo GNNs omit hydrogens and bond orders (causing indigo's false positive), and the
  mutagenicity GNN has a test weighted F1 of 0.794, so faithful explanations can describe wrong
  predictions.
- **Browser cap in Build your own.** To keep exact explanations responsive in the browser, *Build
  your own* caps user-assembled molecules at 15 heavy atoms (at most :math:`2^{15} = 32{,}768`
  maskings).

.. _graphshapiq-sec-code:

Explain It Yourself
-------------------

GraphSHAP-IQ is built into ``shapiq`` as :class:`~shapiq.explainer.GraphExplainer`. It accepts any
PyTorch Geometric model callable as ``model(x, edge_index, batch)`` that exposes its message-passing
depth via ``num_layers``. The snippet below defines the demo's 3-layer GIN with sum pooling and a
linear readout returning log-odds:

.. code-block:: python

   import base64
   import json
   import urllib.request

   import numpy as np
   import torch
   from torch_geometric.data import Data
   from torch_geometric.nn import GIN, global_add_pool

   import shapiq


   class GNN(torch.nn.Module):
       """A GIN with sum pooling and a linear output layer, which returns the log-odds."""

       def __init__(self, n_features: int = 11, hidden: int = 32, num_layers: int = 3) -> None:
           super().__init__()
           self.num_layers = num_layers  # determines the receptive fields
           self.gin = GIN(n_features, hidden, num_layers, out_channels=hidden)
           self.readout = torch.nn.Linear(hidden, 1)

       def forward(self, x, edge_index, batch):
           return self.readout(global_add_pool(self.gin(x, edge_index), batch))

Next, we load the trained mutagenicity GNN weights directly from the demo's data file (where batch
normalization has already been folded into the linear layers; for your own GNN, simply load your
checkpoint) and compute exact 2-SII explanations for 1,3-dinitrobenzene:

.. code-block:: python

   url = (
       "https://raw.githubusercontent.com/mmschlk/shapiq/main/"
       "docs/source/demos/graphshapiq-explorer/assets/data.js"
   )
   data = urllib.request.urlopen(url).read().decode()
   task = json.loads(data[data.index("{") : data.rindex("}") + 1])["tasks"][1]
   model = GNN()
   steps = task["gnn"]["steps"]  # seven linear layers, in the order of the model
   arrays = [np.frombuffer(base64.b64decode(step[key]), "<f4") for step in steps for key in "wb"]
   for parameter, array in zip(model.parameters(), arrays):
       parameter.data = torch.tensor(array).reshape(parameter.shape)

   # 1,3-dinitrobenzene: a benzene ring (atoms 0 to 5) with two nitro groups
   symbols = ["C", "N", "O", "F", "Cl", "Br", "P", "S", "B", "I", "Unk"]
   atoms = ["C", "C", "C", "C", "C", "C", "N", "O", "O", "N", "O", "O"]
   bonds = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)]
   bonds += [(4, 6), (6, 7), (6, 8), (2, 9), (9, 10), (9, 11)]
   graph = Data(
       x=torch.eye(len(symbols))[[symbols.index(atom) for atom in atoms]],
       edge_index=torch.tensor(bonds + [(j, i) for i, j in bonds]).T,
   )

   explainer = shapiq.explainer.GraphExplainer(
       model,
       data=np.array(task["baseline"]),  # the baseline of masked atoms
       index="k-SII",
       max_order=2,
   )
   interactions = explainer.explain(graph)

   n = graph.num_nodes
   print(f"{interactions.estimation_budget:,} of {2**n:,} maskings")
   print(f"exact: {not interactions.estimated}")
   print(f"sum of all contributions: {interactions.values.sum():+.2f}")
   pairs = {S: v for S, v in interactions.dict_values.items() if len(S) == 2}
   for (i, j), value in sorted(pairs.items(), key=lambda pair: -abs(pair[1]))[:5]:
       print(f"{atoms[i]}{i} and {atoms[j]}{j}: {value:+.2f}")

.. code-block:: text

   4,096 of 4,096 maskings
   exact: True
   sum of all contributions: +3.98
   N6 and O8: +1.83
   N9 and O11: +1.83
   N6 and O7: +1.83
   N9 and O10: +1.83
   C2 and C3: +0.28

The four largest interactions are the N–O pairs (+1.83 each), and all contributions (including the
all-masked baseline) sum exactly to the GNN's log-odds of +3.98. On 1,3-dinitrobenzene, 3-hop
neighborhoods cover all 12 atoms so all 4,096 coalitions are evaluated; run the same code on indigo
and GraphSHAP-IQ evaluates only 37,888 of 1,048,576 maskings. Raise ``max_order`` for higher-order
interactions, or pass ``index="Moebius"`` for the raw Möbius decomposition.

Scripts reproducing the figures live in `docs/source/demos/graphshapiq-explorer/compute
<https://github.com/mmschlk/shapiq/tree/main/docs/source/demos/graphshapiq-explorer/compute>`__,
and the GNN training and explorer data scripts live in `docs/source/demos/graphshapiq-common/compute
<https://github.com/mmschlk/shapiq/tree/main/docs/source/demos/graphshapiq-common/compute>`__.

.. _graphshapiq-sec-citation:

.. rst-class:: graphshapiq-citation

Citation
--------

This page accompanies *Exact Computation of Any-Order Shapley Interactions for Graph Neural
Networks* :cite:p:`Muschalik.2025`, which introduces GraphSHAP-IQ. The theoretical results,
Algorithm 1, and Mutagenicity scaling and runtime results come from that paper. All explorer
explanations and figures were computed specifically for this page with ``shapiq`` using GNNs trained
for the demo.

The original paper repository is available at
`github.com/FFmgll/GraphSHAP-IQ <https://github.com/FFmgll/GraphSHAP-IQ>`__. If you use
GraphSHAP-IQ in your research, please cite:

.. code-block:: bibtex

   @inproceedings{Muschalik.2025,
     title     = {Exact Computation of Any-Order Shapley Interactions for
                  Graph Neural Networks},
     author    = {Maximilian Muschalik and Fabian Fumagalli and Paolo Frazzetto and
                  Janine Strotherm and Luca Hermes and Alessandro Sperduti and
                  Eyke H{\"u}llermeier and Barbara Hammer},
     booktitle = {International Conference on Learning Representations (ICLR)},
     year      = {2025},
     url       = {https://openreview.net/forum?id=9tKC0YM8sX}
   }
