# Sill-INR

Research code for *Three-dimensional modelling of sill complexes and their host stratigraphy using dual-field implicit neural representations*. Sill-INR models a sill complex as a finite occupancy domain and its host rocks as an ordered stratigraphic sequence. The two neural representations are trained independently and combined by an intrusion-priority rule.

## Case notebooks

| Notebook | Case | Inputs |
| --- | --- | --- |
| [case_synthetic.ipynb](case_synthetic.ipynb) | Synthetic stepped sill complex | Observation table and stratigraphic configuration in [data/synthetic](data/synthetic/) |
| [case_hobart.ipynb](case_hobart.ipynb) | Hobart dolerite sill complex | Locally supplied Model 1 derived observations and configuration |

The notebooks inspect observations and demonstrate checkpoint queries and loss checks. Supply the appropriate trusted checkpoint under `checkpoints/<case>/seed_46/checkpoint_epoch_1200.pt` for these demonstrations. The Hobart input table and configuration must be obtained separately with permission. Point queries return field values and decoded classes without terrain masking.

## Required packages

Python 3.12, NumPy, pandas and PyTorch. Jupyter is optional for running the notebooks.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Workflow

```mermaid
flowchart LR
    A[Contact, orientation and lithology observations] --> B[Sill-occupancy field]
    A --> C[Host-stratigraphy field]
    B --> D[Intrusion-priority composition]
    C --> D
    D --> E[Geological classes]
```

The [dualfield](dualfield/) package contains the networks, observation adapter, field-specific loss terms and classification metrics. The [scripts](scripts/) directory provides entry points for training, querying coordinates and scoring frozen predictions.

## Run the synthetic case

From the repository root, train with the supplied synthetic observations and the manuscript training budget of 1,200 updates:

```bash
python scripts/train.py --config data/synthetic/Geological_Pilot_P6Fix_K6.json --observations data/synthetic/Geological_Pilot_observations.csv --seed 46 --output outputs/synthetic_seed46
```

See `python scripts/query_points.py --help` for checkpoint and coordinate options, and `python scripts/evaluate_frozen.py --help` for grid-array inputs. The latter computes sill IoU, overall accuracy and frequency-weighted IoU on the reference valid mask.

## Verification and attribution

Frozen synthetic and Hobart loss and gradient checks were compared with the original experiment implementation. Frozen classification metrics were also checked for all three reported seeds. A complete independent retraining and geometry-metric reproduction are outside the scope of these checks.

See [Third-party notices](THIRD_PARTY_NOTICES.md) and the [GeoINR licence](LICENSE.GEOINR.txt) for the upstream material. The Hobart example refers to the [published Model 1 case](https://doi.org/10.1016/j.jsg.2025.105420).
