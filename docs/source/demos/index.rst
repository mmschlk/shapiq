.. role:: shapiq-demo-badge

Demos
=====

.. rst-class:: shapiq-examples-lead

Interactive showcases of what ``shapiq`` explains on real models and datasets. Start with the
featured overview below to see how explanations scale from Shapley values to the full model, then
dive into the model-specific demos underneath.

Demos complement the :doc:`examples <../examples>`: while examples run during every docs build to
teach the API, each demo is precomputed once on larger models (GNNs, TabPFN, CLIP, SigLIP 2) so you
can explore the results interactively right in your browser. Every demo's computation scripts live
in the repository next to its page.

.. grid::
   :gutter: 3
   :class-container: shapiq-cards

   .. grid-item-card:: How Much Does an Explanation Explain?
      :columns: 12
      :link: ../introduction/how-much-explained
      :link-type: doc
      :class-card: shapiq-card shapiq-demo-featured
      :img-top: /_static/images/hero_orders_demo.png
      :img-alt: The orders demo on a wide screen: a molecule's GCN prediction explained at every order, as layers from the Shapley values to the full decomposition above the molecule and the model's mechanism; the layer of order 2 is pointed at, its explanation shown on the card beside the layers, its fit to the model (R² = 0.88) on the plot beside them.

      .. rst-class:: shapiq-demo-badge

      :shapiq-demo-badge:`Start here`

      **From first-order attributions to the full decomposition.** Explore the
      expressivity–interpretability trade-off across GNNs, XGBoost, TabPFN, and SigLIP 2, and see
      how faithfully each interaction order captures the underlying model.

   .. grid-item-card:: FIxLIP: Which Words Go with Which Parts of a Photo?
      :columns: 12 12 6 6
      :link: fixlip/index
      :link-type: doc
      :class-card: shapiq-card shapiq-demo-card
      :img-top: /_static/images/hero_fixlip_demo.png
      :img-alt: The FIxLIP demo: a giraffe drinking at a pond and its caption, with the regions and words that together raise CLIP's similarity the most.

      How well do CLIP and SigLIP 2 match a photo and its caption, and why? Explore cross-modal
      interactions between image regions and words on five COCO photos, explained with FIxLIP and
      approximated with ProxySHAP.

   .. grid-item-card:: GraphSHAP-IQ: Which Atoms Act Together?
      :columns: 12 12 6 6
      :link: graphshapiq-explorer/index
      :link-type: doc
      :class-card: shapiq-card shapiq-demo-card
      :img-top: /_static/images/hero_graphshapiq_explorer_demo.png
      :img-alt: The GraphSHAP-IQ explorer: 1,3-dinitrobenzene, each nitrogen joined to its oxygens by red bands, beside the strongest pairs of atoms.

      Explore exact Shapley values, higher-order interactions, and full Möbius decompositions for
      seven molecules across three graph neural networks, and see why GraphSHAP-IQ avoids all 2ⁿ
      model evaluations. Build your own molecule and watch your browser compute exact interactions
      live.

.. toctree::
   :hidden:

   fixlip/index
   graphshapiq-explorer/index
