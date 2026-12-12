.. role:: orders-red
.. role:: orders-blue
.. role:: orders-orange

How Much Does an Explanation Explain?
=====================================

.. container:: orders-opening

   .. shapiq-demo:: orders
      :step: full
      :fallback: images/hero_orders.png
      :alt: Layers floating above a molecule, each the molecule's explanation at one order of interaction: the Shapley values on top, then the Shapley interactions of order 2, 3 and 4, blank layers standing for the orders 5 to 9, and the full decomposition of all 30 atoms the last; below the molecule, the mechanism, the model itself. Beside them, a plot of their fit to the model rises from R² = 0.36 to 1, a point at the height of every layer.

   .. rst-class:: orders-more

   :ref:`Read the step-by-step guide <orders-sec-summary>`

----

.. _orders-sec-summary:

.. rst-class:: orders-summary

Summary
-------

Feature-based explanations of machine learning models face an **expressivity–interpretability
trade-off**. At one extreme, first-order attributions such as Shapley values assign a single score
to each feature. They are simple, additive, and easy to interpret, but they ignore higher-order
dependencies between features. At the other extreme, the full decomposition assigns a value to
every possible subset of features. It reproduces the model exactly, yet grows exponentially with
the number of features and cannot be interpreted directly.

**Shapley interactions** interpolate between these two extremes. By extending individual
attributions to pairs, triples, and larger groups of features, they capture synergies and
redundancies while keeping explanatory complexity under control. To quantify how much of a model's
behavior each explanation order actually captures, the demo pairs every order with a **faithfulness
score** (:math:`R^2`, from 0 to 1). **Across all five examples on this page, first-order Shapley
values leave a substantial part of the model unexplained, whereas second-order interactions recover
most of the remaining gap.**


Decomposing a Prediction by Interaction Order
---------------------------------------------

The interactive figure at the top combines the input, the model, every explanation order, and a
faithfulness curve in a single view. This section builds that figure up in five stages, from the
prediction task to the full decomposition. All interactive figures on this page stay synchronized:
selecting another example in any figure updates all of them.

.. the figure of demos/orders, built up one step at a time (:step:); the figures of a page share
   their example. The hero above carries the static fallback image for browsers without JavaScript.

The Prediction Task
~~~~~~~~~~~~~~~~~~~

A machine learning model :math:`f` maps an input :math:`x` to a prediction :math:`f(x)`. To
explain this prediction using cooperative game theory, the input is partitioned into individual
entities called **players**, such as the atoms of a molecule, the tabular features of a house, or
the image patches and text tokens of a vision–language input. The explanation task is to attribute
the prediction :math:`f(x)` to these players and their interactions.

Select any of the five examples below to inspect its model and player setup.

.. shapiq-demo:: orders
   :step: problem

.. container:: orders-setup-notes

   .. container:: orders-setup-note orders-setup-molecule is-active

      **Molecule (GCN).** A two-layer graph convolutional network (78% test accuracy) predicts
      whether a 30-atom molecule from Mutagenicity :cite:p:`Morris.2020` is mutagenic
      (:math:`p = 0.996`). The 30 atoms serve as the players: removing an atom sets its node
      features to zero while keeping its bonds. Because a two-layer GCN aggregates information at
      most two hops away, no interaction spans more than 10 atoms, and
      :class:`~shapiq.graph.GraphSHAPIQ` :cite:p:`Muschalik.2025` computes the exact full
      decomposition in 7,693 model evaluations (see the
      :doc:`GraphSHAP-IQ demo <../demos/graphshapiq-explorer/index>` for more).

   .. container:: orders-setup-note orders-setup-house

      **One house (XGBoost).** An XGBoost ensemble of 300 trees of depth 5 (test
      :math:`R^2 = 0.85`) predicts the value of a single house in Los Angeles ($221k). The 8
      tabular features serve as the players: an absent feature is replaced by values sampled from
      100 training houses (interventional explanations). Because each tree path splits on at most 5
      features, :class:`~shapiq.TreeExplainer` computes the exact full decomposition up to order 5.

   .. container:: orders-setup-note orders-setup-tabpfn

      **One house, TabPFN.** The same Los Angeles house is valued at $172k by TabPFN
      :cite:p:`Hollmann.2025`, a tabular foundation model conditioned on 2,000 training houses in
      context (reaching the same test :math:`R^2 = 0.85` as XGBoost). Absent features are removed
      directly from TabPFN's context via :class:`~shapiq.imputer.TabPFNImputer`
      :cite:p:`Rundel.2024`. With :math:`2^8 = 256` feature subsets,
      :class:`~shapiq.ExactComputer` evaluates every interaction order up to 8 exactly.

   .. container:: orders-setup-note orders-setup-houses

      **All houses (XGBoost).** The same depth-5 XGBoost model is explained across 2,000 test
      houses in California ($41k to $551k). Each house is explained across its 8 features with
      :class:`~shapiq.TreeExplainer`. Every dot on the map is colored by how much a selected
      feature or interaction shifts that home's predicted price, providing a global view of
      interactions across the dataset.

   .. container:: orders-setup-note orders-setup-fixlip

      **Describing images (SigLIP 2).** SigLIP 2 :cite:p:`Tschannen.2025` scores the similarity of
      a photo and its caption across three examples from the
      :doc:`FIxLIP demo <../demos/fixlip/index>` (use the thumbnails below the input to switch
      photos). The players are 64 image patches and the caption's text tokens (74 to 83 players in
      total), following FIxLIP :cite:p:`Baniecki.2025`. Because evaluating all :math:`2^{74}`
      subsets is infeasible, :class:`~shapiq.approximator.ProxySHAP` :cite:p:`Thies.2026` fits an
      XGBoost proxy to 10,000 sampled subsets.


The Underlying Mechanism
~~~~~~~~~~~~~~~~~~~~~~~~

Below the input sits the :orders-orange:`orange` layer, which represents the model's underlying
mechanism on this input.

Regardless of the model architecture (a graph neural network, a tree ensemble, or a foundation
model), its behavior across subsets of players can be decomposed exactly into the individual main
effects of single players and the joint effects of every subset of players. Taken together, these
terms form the **full decomposition** (the Möbius transform :cite:p:`Grabisch.1999`), which
reconstructs the model's output on every subset of players without error.

With :math:`n` players, however, this decomposition contains up to :math:`2^n` terms. For a
30-atom molecule, that exceeds a billion terms. The full mechanism is completely expressive and
exact, but infeasible to inspect directly. Where the full decomposition can only be estimated (as
for SigLIP 2), the orange layer is shown blurred.

.. shapiq-demo:: orders
   :step: mechanism


First-Order Explanations: Shapley Values
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To obtain a human-readable summary, first-order attribution methods assign a single score to each
player: its **Shapley value**. In the figure, this layer floats directly above the input, with
:orders-red:`red` indicating a positive contribution and :orders-blue:`blue` indicating a negative
contribution.

The **faithfulness** (:math:`R^2`) plot on the right measures how accurately this first-order
summary predicts the model's behavior when subsets of players are removed. A value of 0 indicates
that the explanation tells no more than the number of present players, while 1 indicates an exact
reconstruction of the model. On the molecule, Shapley values reach :math:`R^2 = 0.36`, leaving
nearly two-thirds of the model's variation unexplained. On the Los Angeles house evaluated by TabPFN,
first-order faithfulness drops to :math:`0.06`.

.. admonition:: Try it
   :class: tip

   Hover (or tap) a numbered badge on the card to read that player's contribution, or hover the
   :orders-orange:`Mechanism` layer at the bottom to compare the first-order summary with the full
   model behavior.

.. shapiq-demo:: orders
   :step: shapley


Higher-Order Explanations: Shapley Interactions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

First-order attributions merge each feature's individual effect with its joint effects with other
features, so they cannot reveal synergies or redundancies between players. For example, latitude
and longitude only locate a house when considered together, and a caption word only matches an
image when paired with the corresponding image patches.

**Shapley interactions** resolve this by extending attributions to groups of players up to a chosen
maximum order :math:`k`:

- **Order 2** assigns values to individual players and all *pairs* of players.
- **Order 3** adds all *groups of three*.
- **Order 4** adds all *groups of four*, and so on.

Each layer in the figure shows the **Faithful Shapley Interaction Index (FSII)**
:cite:p:`Tsai.2022`, which yields the most faithful additive approximation of the model at that
order. Increasing the order from 1 to 2 already recovers most of the variation missed by Shapley
values: faithfulness rises from :math:`0.36` to :math:`0.88` on the molecule, and from
:math:`0.36` to :math:`0.995` on the XGBoost house.

.. admonition:: Try it
   :class: tip

   Drag the slider down through orders 1 to 4 to observe how faithfulness increases with order.
   Click a layer to pin it, then hover the numbered badges on the card; each tooltip reports the
   combined contribution of the selected players at that order (their individual effects plus their
   interactions).

.. shapiq-demo:: orders
   :step: interactions


All Orders and the Full Decomposition
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Continuing past order 4 yields the complete stack shown at the top of the page. The thin blank
layers represent the intermediate orders between 4 and the highest active interaction order; hovering
any of them previews that order's explanation. At the bottom of the stack sits the **full
decomposition**, where the explanation matches the underlying mechanism.

Two features of the faithfulness curve reflect structural and computational properties of the
underlying model:

- **Structural interaction ceiling.** Many model families cannot represent interactions beyond a
  fixed order. Decision trees of depth 5 split on at most 5 features per path, so 5-FSII is already
  exact. A two-layer GCN only aggregates nodes within two hops, so no group larger than 10 atoms
  interacts; accordingly, the molecule's curve runs dashed from order 10 to 30.
- **Estimation gap (hatched gray).** For large black-box models such as SigLIP 2 (74 to 83 players,
  more than :math:`10^{22}` subsets), exact evaluation of all subsets is impossible. Instead,
  ``shapiq`` fits a surrogate approximation from sampled subsets. The gray hatched **estimation
  gap** indicates how much of the model's behavior the approximation leaves unexplained.

.. shapiq-demo:: orders
   :step: full


----


Comparison Across the Five Examples
-----------------------------------

Switching between the tabs in any figure above highlights how strongly interaction structure varies
across model families, from depth-bounded tree ensembles to tabular foundation models and
vision–language encoders. Across all five examples, first-order Shapley values miss a substantial
share of the model's behavior, while pairwise interactions recover most of the gap.

.. list-table:: Faithfulness (:math:`R^2`) across the five examples
   :class: shapiq-table
   :header-rows: 1
   :widths: 18 14 10 10 12 14 22

   * - Example
     - Model
     - Order 1
     - Order 2
     - Full
     - Method
     - Key observation
   * - **Molecule**
     - 2-layer GCN
     - 0.36
     - 0.88
     - 1.00 (exact)
     - ``GraphSHAP-IQ``
     - Pairs capture nitro-group bonds; order 4 reaches 0.998.
   * - **One house**
     - XGBoost (depth 5)
     - 0.36
     - 0.995
     - 1.00 (exact)
     - ``TreeExplainer``
     - Latitude × longitude accounts for almost the entire gap.
   * - **One house, TabPFN**
     - TabPFN v2
     - 0.06
     - 0.84
     - 1.00 (exact)
     - ``TabPFNImputer``
     - Same test accuracy as XGBoost, but stronger higher-order interactions.
   * - **All houses**
     - XGBoost (2,000 homes)
     - 0.79 avg.
     - 0.996 avg.
     - 1.00 (exact)
     - ``TreeExplainer``
     - Pairwise location interactions dominate globally across California.
   * - **Describing images**
     - SigLIP 2 (3 photos)
     - 0.22–0.68
     - 0.60–0.85
     - 0.77–0.92 (est.)
     - ``ProxySHAP``
     - Links caption words to image patches and reveals spurious correlations.


----


Faithfulness and Limitations
----------------------------

This section defines how the faithfulness score (:math:`R^2`) in the demo is computed and outlines
practical considerations when choosing an explanation order.

Measuring Faithfulness
~~~~~~~~~~~~~~~~~~~~~~

Any explanation up to order :math:`k` defines an additive surrogate :math:`\hat{v}` of the
underlying explanation game :math:`v`: given a coalition :math:`S` of present players,
:math:`\hat{v}(S)` sums the values of all single players and interactions contained in :math:`S`.

To measure how faithfully :math:`\hat{v}` approximates :math:`v`, both are evaluated on coalitions
drawn from the **Shapley distribution** (the weighting used by KernelSHAP): a coalition size
:math:`s \in \{1, \dots, n - 1\}` is selected with probability proportional to
:math:`1 / (s(n - s))`, and all coalitions of size :math:`s` are weighted equally.

In many games, much of the variance in :math:`v(S)` depends only on how many players are present
rather than which specific players are included. For the molecule, coalition size alone explains
98% of the output variance, which would make a standard :math:`R^2` appear artificially high. The
demo therefore reports :math:`R^2` beyond coalition size, comparing the explanation's squared
error against the variance among coalitions of the same size:

.. math::

   R^2 = 1 - \frac{\sum_S w(S) \, \big(v(S) - \hat{v}(S)\big)^2}{\sum_S w(S) \, \big(v(S) - \bar{v}_{|S|}\big)^2},

where :math:`w(S)` is the Shapley weight of coalition :math:`S`, :math:`v(S)` is the game value,
:math:`\hat{v}(S)` is the explanation's prediction, and :math:`\bar{v}_s` is the mean game value
across coalitions of size :math:`s`.

In words:

- :math:`R^2 = 0` means the explanation predicts no better than the average output for a coalition
  of size :math:`|S|`.
- :math:`R^2 = 1` means the explanation reproduces the game output on every coalition exactly.
- Under these weights, **FSII** of order :math:`k` :cite:p:`Tsai.2022` minimizes the numerator
  among all order-:math:`k` explanations. For exact explanations, :math:`R^2` is monotonically
  non-decreasing with order :math:`k`, and the full Möbius decomposition :cite:p:`Grabisch.1999`
  achieves :math:`R^2 = 1`.
- For approximate explanations, the full decomposition corresponds to the fitted proxy model (up to
  depth 10 for SigLIP 2). The difference between its :math:`R^2` and 1 is the **estimation gap**
  shown in hatched gray.

Practical Considerations
~~~~~~~~~~~~~~~~~~~~~~~~

- **Balancing expressivity and interpretability.** Higher interaction orders improve faithfulness,
  but the number of terms grows combinatorially: order 1 produces :math:`n` values, order 2 adds
  :math:`\binom{n}{2}` pairs, and higher orders can yield thousands of terms. In practice, the best
  choice is the lowest order whose faithfulness is sufficient for the analysis (often order 2).
- **Sensitivity to feature removal.** Removal-based explanations depend on how absent players are
  handled: zeroing node features (GCN), sampling 100 background houses (XGBoost), dropping columns
  from TabPFN's context (:class:`~shapiq.imputer.TabPFNImputer`), or masking image patches and text
  tokens (SigLIP 2).
- **Approximation error in high dimensions.** When exact computation is infeasible, ``shapiq``
  relies on approximation algorithms. Checking the estimation gap shows how closely the surrogate
  matches the original model.


Explain It Yourself
-------------------

Every explanation shown in the demo was computed directly with ``shapiq``. Select a tab below for
the core code snippet of each model family.

.. tab-set::

   .. tab-item:: Molecule

      :class:`~shapiq.graph.GraphSHAPIQ` :cite:p:`Muschalik.2025` exploits the GCN's local
      receptive fields to compute the exact full decomposition in 7,693 model evaluations instead
      of :math:`2^{30}`, and then converts it to any order of FSII without re-evaluating the model:

      .. code-block:: python

         from shapiq.graph import GraphSHAPIQ
         from shapiq_games import GraphGame

         game = GraphGame(model, molecule, class_index=0)  # logit of "mutagen"
         graphshapiq = GraphSHAPIQ(game, game.graph)
         print(graphshapiq.budget)  # 7693

         full = graphshapiq("Moebius", order=game.n_players)  # exact full decomposition
         explanations = {k: graphshapiq("FSII", order=k) for k in (1, 2, 3, 4)}  # SV for k = 1

      The two-layer GCN is trained following the GraphSHAP-IQ setup (batch normalization,
      LeakyReLU, dropout, sum pooling, and a linear readout, trained with Adam on 80% of
      Mutagenicity), achieving 78% test accuracy.

   .. tab-item:: Houses

      :class:`~shapiq.TreeExplainer` computes exact interactions of any order for tree ensembles
      (using the Woodelf algorithm when ``shapiq[tree]`` is installed):

      .. code-block:: python

         import numpy as np
         from sklearn.datasets import fetch_california_housing
         from sklearn.model_selection import train_test_split
         from xgboost import XGBRegressor

         import shapiq

         X, y = fetch_california_housing(return_X_y=True)
         X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
         model = XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.1, random_state=0)
         model.fit(X_train, y_train)

         # an absent feature takes its values from 100 training houses
         background = X_train[np.random.default_rng(0).choice(len(X_train), 100, replace=False)]
         explainer = shapiq.TreeExplainer(
             model, mode="interventional", reference_dataset=background, index="FSII", max_order=2
         )
         pairs = explainer.explain_X(X_test[:150])  # 2-FSII for 150 houses, in about a second
         print(pairs[0][(6, 7)])  # latitude x longitude interaction of the first house

      Pass ``index="Moebius"`` and ``max_order=8`` to obtain the full decomposition and convert
      every order of FSII from it. On the test houses, this model reaches :math:`R^2 = 0.85`.

   .. tab-item:: TabPFN

      With 8 features, there are only :math:`2^8 = 256` subsets.
      :class:`~shapiq.imputer.TabPFNImputer` drops absent columns from TabPFN's context, and
      :class:`~shapiq.ExactComputer` evaluates all 256 subsets exactly:

      .. code-block:: python

         from tabpfn import TabPFNRegressor
         from tabpfn.constants import ModelVersion

         import shapiq

         # x_context, y_context: 2,000 training houses; x_test: test houses (for the mean prediction)
         model = TabPFNRegressor.create_default_for_version(
             ModelVersion.V2,
             n_estimators=1,
             inference_config={"FEATURE_SHIFT_METHOD": None, "FINGERPRINT_FEATURE": False},
             random_state=0,
             ignore_pretraining_limits=True,  # a context of more than 1,000 houses on a CPU
         ).fit(x_context, y_context)
         game = shapiq.TabPFNImputer(
             model, x_context, y_context, x_test=x_test, predict_function=lambda m, x: m.predict(x)
         ).fit(house)
         full = shapiq.ExactComputer(game)("Moebius")  # exact full decomposition from all 256 subsets

   .. tab-item:: Images

      For large black-box models such as SigLIP 2 (74 players),
      :class:`~shapiq.approximator.ProxySHAP` :cite:p:`Thies.2026` fits an XGBoost proxy to 10,000
      sampled subsets; without residual adjustment, :class:`~shapiq.tree.InterventionalTreeSHAPIQ`
      reads the proxy's full decomposition directly off its trees:

      .. code-block:: python

         import numpy as np
         from xgboost import XGBRegressor

         import shapiq
         from shapiq.tree import InterventionalTreeSHAPIQ

         # game: the FIxLIP demo's game of SigLIP 2, the elephant and its caption (74 players)
         n = game.n_players
         # coalition sizes weighted by the Shapley distribution: 1 / (s (n - s)), excluding 0 and n
         sizes = np.arange(n + 1)
         weights = np.where((sizes > 0) & (sizes < n), 1 / np.maximum(sizes * (n - sizes), 1), 0)

         approximator = shapiq.approximator.ProxySHAP(
             n=n,
             index="FSII",
             sampling_weights=weights,
             # trees of up to 64 leaves, which may grow 10 deep
             proxy_model=XGBRegressor(
                 n_estimators=1000,
                 max_depth=10,
                 grow_policy="lossguide",
                 max_leaves=64,
                 learning_rate=0.05,
                 reg_lambda=5.0,
             ),
             adjustment=False,
         )
         approximator.approximate(budget=10_000, game=game)

         # read the proxy's exact full decomposition (tree paths split on at most 10 players)
         explainer = InterventionalTreeSHAPIQ(
             approximator.proxy_model, data=np.zeros((1, n)), index="Moebius", max_order=10
         )
         full = explainer.explain_function(np.ones((1, n)))


Further Reading
---------------

The following pages provide additional background on Shapley interactions, vision–language
explanations, and getting started with ``shapiq``.

.. grid:: 1 1 3 3
   :gutter: 3
   :class-container: shapiq-cards

   .. grid-item-card:: :octicon:`light-bulb` What Are Shapley Interactions?
      :link: index
      :link-type: doc
      :class-card: shapiq-card

      An intuitive introduction to feature interactions using California housing force plots.

   .. grid-item-card:: :octicon:`image` FIxLIP Vision–Language Demo
      :link: ../demos/fixlip/index
      :link-type: doc
      :class-card: shapiq-card

      Detailed study of CLIP and SigLIP 2 image–text similarity using cross-modal interactions.

   .. grid-item-card:: :octicon:`rocket` Quickstart Guide
      :link: start
      :link-type: doc
      :class-card: shapiq-card

      Compute Shapley values and interactions for your own models in a few lines of Python.
