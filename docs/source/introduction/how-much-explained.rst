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

The Big Idea
------------

Standard AI explanations give you **one number per feature** — like Shapley values (SHAP). They are
easy to read, but they leave out everything features do *together*. Every explanation sits on a
trade-off between **simplicity** and **faithfulness**:

- **Simple (Order 1 — Shapley values):** One score per input feature. Easy to read, but blind to
  teamwork between features.
- **In between (Orders 2, 3, 4 — Shapley interactions):** Adds scores for pairs, triples, and
  larger groups of features acting together.
- **Complete (Full decomposition):** Scores every possible group of features. **100% faithful to
  the model**, yet far too complex for a human to read.

Each layer is paired with a **faithfulness score** (:math:`R^2`, from 0 to 1) measuring how much of
the model's real behavior it captures. **Across all five examples on this page, standard Shapley
values miss a large part of the model — sometimes almost all of it — while adding just pairwise
interactions recovers most of the gap.**


The Figure, Step by Step
------------------------

The interactive figure at the top packs a lot into one view. Below, we build it up from scratch in
five steps — starting from a single prediction, peeking at the model's full mechanism, and then
adding interaction orders one layer at a time. **All interactive figures on this page stay in
sync:** switch the example in any of them, and every figure below follows along.

.. the figure of demos/orders, built up one step at a time (:step:); the figures of a page share
   their example. The hero above carries the static fallback image for browsers without JavaScript.

1. Start with a Prediction
~~~~~~~~~~~~~~~~~~~~~~~~~~

Every machine learning model :math:`f` turns an input :math:`x` into a prediction :math:`f(x)`.
Each input is built from individual pieces — we call them **players**: the atoms of a molecule, the
features of a house, or the image patches and words of a caption. The question behind every
explanation is simple: **why did the model make this prediction?**

Click any of the five examples below to inspect its setup.

.. shapiq-demo:: orders
   :step: problem

.. container:: orders-setup-notes

   .. container:: orders-setup-note orders-setup-molecule is-active

      **Setup — Molecule (GCN):** A 2-layer graph convolutional network (78% test accuracy)
      predicts whether a 30-atom molecule from Mutagenicity :cite:p:`Morris.2020` is mutagenic
      (:math:`p = 0.996`). The **players** are the 30 atoms: hiding an atom zeroes its features
      while keeping its bonds. Because a 2-layer GCN only mixes atoms within two hops, no
      interaction exceeds 10 atoms, letting :class:`~shapiq.graph.GraphSHAPIQ`
      :cite:p:`Muschalik.2025` compute the exact explanation in 7,693 model evaluations.

   .. container:: orders-setup-note orders-setup-house

      **Setup — One house (XGBoost):** A 300-tree XGBoost model of depth 5 (test :math:`R^2 = 0.85`)
      predicts the price of a single house in Los Angeles ($221k). The **players** are its 8
      tabular features: hiding a feature replaces it with values sampled from 100 training houses
      (interventional explanations). Because tree paths split on at most 5 features,
      :class:`~shapiq.TreeExplainer` computes the exact full decomposition up to order 5.

   .. container:: orders-setup-note orders-setup-tabpfn

      **Setup — One house, TabPFN:** The exact same Los Angeles house, valued at $172k by TabPFN
      :cite:p:`Hollmann.2025`, a tabular foundation model reading 2,000 training houses in context
      (matching XGBoost's test :math:`R^2 = 0.85`). The **players** are the same 8 features,
      removed directly from TabPFN's context via :class:`~shapiq.imputer.TabPFNImputer`
      :cite:p:`Rundel.2024`; with only :math:`2^8 = 256` subsets, :class:`~shapiq.ExactComputer`
      evaluates every order up to 8 exactly.

   .. container:: orders-setup-note orders-setup-houses

      **Setup — All houses (XGBoost):** The same depth-5 XGBoost model explained globally across
      2,000 California test houses ($41k to $551k). Each house is explained across its 8 features
      with :class:`~shapiq.TreeExplainer`, and every dot on the map is colored by how much a
      selected feature or interaction moves that home's predicted price — showing how interactions
      behave across an entire dataset, not just one prediction.

   .. container:: orders-setup-note orders-setup-fixlip

      **Setup — Describing images (SigLIP 2):** SigLIP 2 :cite:p:`Tschannen.2025` scores how well a
      photo matches its caption across three examples from our
      :doc:`FIxLIP demo <../demos/fixlip/index>` (use the thumbnails below the input to switch
      photos). The **players** are 64 image patches plus the caption's words (74–83 players in
      total), as in FIxLIP :cite:p:`Baniecki.2025`. Since checking all :math:`2^{74}` subsets is
      impossible, :class:`~shapiq.approximator.ProxySHAP` :cite:p:`Thies.2026` approximates the
      explanation from 10,000 sampled subsets.


2. Inside the Model: The Mechanism
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Below the input sits the :orders-orange:`orange` layer: what the model is *actually* doing under
the hood.

No matter how complicated a model looks — a deep neural network, a tree ensemble, or a foundation
model — its prediction can always be broken down into the effect of each individual player **plus**
the extra effect of every possible group of players working together. List all of those terms, and
you have the model's **full mechanism**.

The catch is scale. With :math:`n` players, there are up to :math:`2^n` possible groups. For a
30-atom molecule, that is **more than a billion terms**. The full mechanism is completely exact,
and completely unreadable. *(For huge black-box models like SigLIP 2, even this underlying
mechanism has to be estimated, which is why it appears blurred.)*

.. shapiq-demo:: orders
   :step: mechanism


3. The Simplest View: Shapley Values
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Since nobody can read a billion terms, explanations start as simply as possible: **one number per
player**, its **Shapley value**. It floats right above the input: :orders-red:`red` pushes the
prediction up, and :orders-blue:`blue` pulls it down.

But how much of the model's mechanism does this simple summary actually capture? Look at the
**faithfulness** (:math:`R^2`) plot on the right. We test the explanation by hiding random subsets
of players and checking whether the explanation still predicts what the model outputs:

- **0** means it tells you no more than how many players are present.
- **1** means it reproduces the model's behavior exactly.

On the molecule, Shapley values reach only :math:`R^2 = 0.36` — nearly two-thirds of the model's
reasoning is still missing. On a house priced by TabPFN, they drop all the way to :math:`0.06`.

.. admonition:: Try it
   :class: tip

   Hover (or tap) any numbered badge on the card to read what that player adds in plain English, or
   hover the :orders-orange:`Mechanism` layer at the bottom to see how much complexity Shapley
   values leave behind.

.. shapiq-demo:: orders
   :step: shapley


4. Adding Teamwork: Interactions, Order by Order
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

What Shapley values miss is **teamwork** — cases where two or more players mean something together
that neither means alone (like a house's latitude and longitude, or a word matching a specific patch
of an image).

**Shapley interactions** add that teamwork back, one level at a time:

- **Order 2** scores every *pair* of players in addition to single players.
- **Order 3** adds every *group of three*.
- **Order 4** adds every *group of four*, and so on.

Each layer uses **Faithful Shapley Interactions (FSII)** :cite:p:`Tsai.2022` — the explanation of
that order that fits the model as closely as mathematically possible. Watch the curve on the right
as you move down: **pairs alone usually recover most of what Shapley values miss.** On the
molecule, faithfulness jumps from :math:`0.36` to :math:`0.88`. On the XGBoost house, it leaps from
:math:`0.36` to :math:`0.995`.

.. admonition:: Try it
   :class: tip

   Drag the slider down through orders 1 to 4 and watch the faithfulness score climb. Click any
   layer to pin it, then hover the numbered badges on the card — each tooltip shows the **combined
   contribution** of those players at that order (their individual effects plus their interactions).

.. shapiq-demo:: orders
   :step: interactions


5. The Complete Picture: From Simple to Exact
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Keep going past order 4 and you reach the full stack you saw at the top of the page. The thin blank
layers in between represent the higher orders — hover any of them to peek at that order's
explanation — leading down to the **full decomposition**, where the explanation finally catches up
to the model's mechanism.

Two details on the faithfulness plot reveal a lot about the model itself:

- **Where the layers stop (natural complexity ceiling).** Many models physically *cannot* combine
  more than a fixed number of players at once. Decision trees of depth 5 stop at order 5 (so
  5-FSII is already exact); a 2-layer graph neural network only sees atoms within two bonds, so no
  group larger than 10 atoms interacts — that is why the molecule's curve turns dashed from order
  10 to 30.
- **The gray hatched area (the estimation gap).** For large black boxes like SigLIP 2 (74+ players,
  over :math:`10^{22}` possible subsets), no algorithm can check every subset. Instead, ``shapiq``
  approximates the explanation from a sample. The gray hatched **estimation gap** honestly shows
  how much of the model's behavior the approximation still misses.

.. shapiq-demo:: orders
   :step: full


----


What the Five Examples Reveal
-----------------------------

Switch between the tabs in any figure above to compare how differently real models behave — from
tree ensembles to tabular foundation models and vision–language encoders. Across all five setups,
standard Shapley values (Order 1) miss a large share of the model, while pairwise interactions
(Order 2) recover most of it.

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
     - Key takeaway
   * - **Molecule**
     - 2-layer GCN
     - 0.36
     - 0.88
     - 1.00 (exact)
     - ``GraphSHAP-IQ``
     - Pairs reveal chemical bonds; order 4 hits 0.998.
   * - **One house**
     - XGBoost (depth 5)
     - 0.36
     - 0.995
     - 1.00 (exact)
     - ``TreeExplainer``
     - Latitude × longitude explains almost everything.
   * - **One house, TabPFN**
     - TabPFN v2
     - 0.06
     - 0.84
     - 1.00 (exact)
     - ``TabPFNImputer``
     - Same accuracy as XGBoost, much deeper interactions.
   * - **All houses**
     - XGBoost (2,000 homes)
     - 0.79 avg.
     - 0.996 avg.
     - 1.00 (exact)
     - ``TreeExplainer``
     - Interactions light up California's map globally.
   * - **Describing images**
     - SigLIP 2 (3 photos)
     - 0.22–0.68
     - 0.60–0.85
     - 0.77–0.92 (est.)
     - ``ProxySHAP``
     - Links words to pixels — and exposes model shortcuts.


----


Under the Hood
--------------

This section covers the technical details behind the demo: how the faithfulness score is defined
and what trade-offs to keep in mind when choosing an interaction order.

How Faithfulness (:math:`R^2`) Is Measured
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Every explanation is a simplified model :math:`\hat{v}` of the original model :math:`v`: given any
subset (coalition) :math:`S` of active players, the explanation predicts the model's output by
summing the values of all single players and groups contained in :math:`S`.

To measure how faithful :math:`\hat{v}` is, we evaluate both the model and the explanation on
subsets drawn from the **Shapley distribution** (the weights used by KernelSHAP): a subset size
:math:`s \in \{1, \dots, n - 1\}` is picked with probability proportional to :math:`1 / (s(n - s))`,
and every subset of that size is equally likely.

There is one subtle catch: **often, most of a model's output changes simply because of *how many*
players are present, not *which* ones.** For the molecule, subset size alone accounts for 98% of
the output spread — so a naive :math:`R^2` would make almost any explanation look deceptively good.
Instead, we measure **:math:`R^2` beyond size**, comparing the explanation's error against the
variation among subsets of the *same* size:

.. math::

   R^2 = 1 - \frac{\sum_S w(S) \, \big(v(S) - \hat{v}(S)\big)^2}{\sum_S w(S) \, \big(v(S) - \bar{v}_{|S|}\big)^2},

where :math:`w(S)` is the Shapley weight of subset :math:`S`, :math:`v(S)` is the model's output,
:math:`\hat{v}(S)` is the explanation's prediction, and :math:`\bar{v}_s` is the model's average
output over all subsets of size :math:`s`.

In words:

- **:math:`R^2 = 0`** means the explanation does no better than predicting the average output for
  that number of players.
- **:math:`R^2 = 1`** means the explanation reproduces the model's output on every subset exactly.
- Under these weights, **FSII of order :math:`k`** :cite:p:`Tsai.2022` is by definition the best
  possible order-:math:`k` fit to the model. For an exact explanation, :math:`R^2` never decreases
  as the order grows, and the full decomposition — the **Möbius transform**
  :cite:p:`Grabisch.1999` — always reaches :math:`R^2 = 1`.
- For large black-box models where the explanation is estimated from a sample of subsets, the full
  decomposition is the decomposition of the fitted proxy (whose trees grow up to depth 10 here).
  Whatever falls short of :math:`1` is the **estimation gap** (hatched in gray).

What to Keep in Mind
~~~~~~~~~~~~~~~~~~~~

- **Higher order is more faithful, not automatically better.** Order 1 has :math:`n` numbers;
  order 2 has :math:`\binom{n}{2}` pairs; order 4 can have thousands. The sweet spot is usually the
  *lowest* order whose faithfulness is high enough for your question — very often order 2.
- **How you hide players matters.** Removal-based explanations depend on how absent players are
  represented: zeroing atom features (GCN), sampling 100 background houses (XGBoost), dropping
  columns from TabPFN's context (:class:`~shapiq.imputer.TabPFNImputer`), or masking image patches
  and text tokens (SigLIP 2).
- **Watch the estimation gap on large models.** When exact computation is infeasible, ``shapiq``
  approximates the interactions — and the estimation gap tells you how far you can trust the
  surrogate.


Try It Yourself in ``shapiq``
-----------------------------

Every explanation in the demo was computed directly with ``shapiq``. Pick a tab below to see the
core snippet for each model family:

.. tab-set::

   .. tab-item:: Molecule

      :class:`~shapiq.graph.GraphSHAPIQ` :cite:p:`Muschalik.2025` exploits the GCN's local
      receptive fields to compute the exact full decomposition in 7,693 model evaluations instead
      of :math:`2^{30}` — then converts it to any order of FSII without re-running the model:

      .. code-block:: python

         from shapiq.graph import GraphSHAPIQ
         from shapiq_games import GraphGame

         game = GraphGame(model, molecule, class_index=0)  # logit of "mutagen"
         graphshapiq = GraphSHAPIQ(game, game.graph)
         print(graphshapiq.budget)  # 7693

         full = graphshapiq("Moebius", order=game.n_players)  # exact full decomposition
         explanations = {k: graphshapiq("FSII", order=k) for k in (1, 2, 3, 4)}  # SV for k = 1

      The 2-layer GCN is trained as in GraphSHAP-IQ's experiments (batch normalization, LeakyReLU,
      dropout, sum pooling, and a linear readout, trained with Adam on 80% of Mutagenicity),
      reaching 78% test accuracy.

   .. tab-item:: Houses

      :class:`~shapiq.TreeExplainer` computes exact interactions of any order for tree ensembles
      (using the fast Woodelf algorithm when ``shapiq[tree]`` is installed):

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

      For large black-box models like SigLIP 2 (74 players), :class:`~shapiq.approximator.ProxySHAP`
      :cite:p:`Thies.2026` fits an XGBoost proxy to 10,000 sampled subsets; without residual
      adjustment, :class:`~shapiq.tree.InterventionalTreeSHAPIQ` reads the proxy's full
      decomposition directly off its trees:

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


Where to Go Next
----------------

Ready to dig deeper into interaction indices, vision–language explanations, or your own models?

.. grid:: 1 1 3 3
   :gutter: 3
   :class-container: shapiq-cards

   .. grid-item-card:: :octicon:`light-bulb` What Are Shapley Interactions?
      :link: index
      :link-type: doc
      :class-card: shapiq-card

      A visual introduction to feature interactions using California housing force plots.

   .. grid-item-card:: :octicon:`image` FIxLIP Vision–Language Demo
      :link: ../demos/fixlip/index
      :link-type: doc
      :class-card: shapiq-card

      Deep dive into explaining CLIP and SigLIP 2 image–text similarity with cross-modal
      interactions.

   .. grid-item-card:: :octicon:`rocket` Quickstart Guide
      :link: start
      :link-type: doc
      :class-card: shapiq-card

      Compute Shapley values and interactions for your own models in a few lines of Python.
