.. _regularisation-parameter-coupling:

Coupling of regularisation parameters
-------------------------------------

**Context**

The regularisation parameter appears in both the dictionary learning and signal
reconstruction stages.

**Rationale**

Although both stages share a sparse coding formulation, the dictionary is
typically trained using an estimated regularisation parameter. The
reconstruction parameter is subsequently optimised for the target application.

**Open questions**

* How sensitive is reconstruction performance to the discrepancy between both
  parameters?
* Would joint optimisation provide measurable benefits outweighting the
  computational cost?

**Related API**

* :py:class:`clawdia.dictionaries.DictionarySpams`