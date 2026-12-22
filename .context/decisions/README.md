# Architecture Decision Records

Architecture Decision Records (ADRs) capture significant decisions that shape the project: choice of stack, structural patterns, trade-offs accepted, alternatives rejected. Tuck them all in here so they are easy to find later.

## Convention

- One file per decision: `NNNN-short-kebab-title.md`, zero-padded to four digits.
- `0000-template.md` is the template; copy it to start a new ADR. Do not edit `0000-template.md` itself.
- Number sequentially. The next ADR after `0009-...` is `0010-...`.
- Status flows `proposed` -> `accepted` -> (later) `superseded by ADR-NNNN`. Never delete an ADR; supersede it.
- Keep each ADR short. If it grows past two screens, you are probably writing a design doc, not a decision.

## When to write an ADR

Write one when a decision:
- Will be hard or expensive to reverse.
- Cuts off other reasonable paths a future contributor might wonder about.
- Has been argued about more than once.
- Embeds a constraint (legal, performance, schedule) that is not obvious from the code.

Do not write one for routine choices that are obvious from reading the code.

## Index

Add new entries here as you create ADRs:

- ADR 0000 - template (do not edit)
- ADR 0001 - [Rewrite the PyTorch backend as a natural-gradient EM port, not Adam+autograd](0001-torch-backend-natural-gradient-em.md) (accepted)
- ADR 0002 - [Adaptive-PDF selection via the amica15 density families](0002-adaptive-pdf-families.md) (accepted)
- ADR 0003 - [Return the best-log-likelihood iterate from AMICATorchNG.fit](0003-best-iterate-safeguard.md) (accepted)
- ADR 0004 - [Rank-deficient input handling and a relative eigenvalue floor](0004-rank-deficient-input-handling.md) (accepted)
- ADR 0005 - [Restore the PCA residual in the MNE export](0005-restore-pca-residual-in-mne-export.md) (accepted)
- ADR 0006 - [Components are rows of each stored mixing block](0006-component-orientation.md) (accepted; amends ADR 0001; storage amended by ADR 0007)
- ADR 0007 - [Store the mixing matrix with one component per row](0007-component-row-layout.md) (accepted; amends ADRs 0001 and 0006)
- ADR 0008 - [Follow the reference's iteration order](0008-iteration-order.md) (accepted)
- ADR 0009 - [A float32 fit ignores log-likelihood decreases within its rounding error](0009-float32-ll-decrease-tolerance.md) (accepted)
