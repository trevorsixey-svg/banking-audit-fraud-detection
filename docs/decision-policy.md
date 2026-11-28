# Illustrative decision and review policy

- **Model signal:** calibrated score compared with a validation-selected threshold.
- **Rule signal:** one or more deterministic rule identifiers.
- **Review queue:** union of model and rule flags.
- **Outcome:** not determined by this application. Any real decision belongs to authorised investigators under an approved institutional policy.

The demonstration cost function is:

`Total cost = 250 × false negatives + 8 × false positives + 2 × alerts`

The threshold is selected on validation data subject to a maximum 3% alert rate. These values are hypothetical. They must not be treated as banking loss estimates or operational recommendations.
