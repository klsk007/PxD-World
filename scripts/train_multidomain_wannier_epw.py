#!/usr/bin/env python3
"""Train or evaluate a multi-domain Wannier head with the shared Hyd81 trainer.

Pass --hr-manifest for zero-iteration H(R) anchors and --band-manifest for
active DFT or MLWF spectra. Optionally include --wannier-root for Hyd81.
The presence of a manifest enables local context and the MultiDomain filename.
"""

if __package__:
    from .train_hydride_wannier_epw import main
else:
    from train_hydride_wannier_epw import main


if __name__ == "__main__":
    main()
