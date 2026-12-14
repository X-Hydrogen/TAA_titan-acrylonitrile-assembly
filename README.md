# Local Nitrile Order Persists during Layer Mixing at Titan-like Lake Surfaces

These inputs and numerical results describe acrylonitrile (AN) layers in liquid methane and ethane at 94 K. The study follows the location of AN, the relative orientation of nearby nitrile groups and the identities of molecules in contact.

## Study design

Each of 24 cells contains 128 AN molecules, initially 64 on each face of a hydrocarbon slab in a periodic 32 x 32 x 160 angstrom box. The digits in a cell label give a nominal ethane count per 512 solvent molecules (000, 077, 154 or 256). The last digit identifies one of three preparations.

- **M** uses a common AN arrangement for all four compositions within each preparation index. The initial liquid thickness varies with composition.
- **I** uses independent packings. Integer solvent inventories vary among cells. For example, I256-2 contains 232 methane and 232 ethane molecules.

Each production record covers 10 ns after removal of the restraints (240 ns total). Between-preparation comparisons use cells as units. Frames and overlapping observations within a cell are correlated.

## File guide

| Location | Contents |
| --- | --- |
| `structures/<cell>/` | `release.data` at production time zero, including LAMMPS topology, coefficients and release velocities. |
| `forcefield/templates.json` | Types, charges, coordinates, masses, coefficients and local connectivity. |
| `md_inputs/` | Shared layer and cell-specific Packmol inputs, templates, topology builder, preparation and production decks. |
| `analysis/` | Python routines for periodic reconstruction, spatial distributions, orientation, contacts, distance matching and dimer energetics. |
| `source_data/cells.csv` | Molecular inventories, atom counts and seeds. |
| `source_data/fig1_*` | Species mass-density profiles and raw central densities. Panel f averages the 20 central half-angstrom bins at 10 ns. |
| `source_data/fig2_*` | 264 central counts at integer nanoseconds. Smoothed densities are separate observables. |
| `source_data/fig3_*` | Separation of the two original populations, contact mixing and local solvent composition. |
| `source_data/fig4_*` | Observed and reference orientations, distance-bin counts and excess sums, and cell-level contrasts. |
| `dft/` | Frozen geometries, three ORCA inputs per dimer and two Figure 5 energy tables. Q01-Q03 correspond to panels a-c. |
| Other `source_data/` tables | Initial contacts, angular shells, neighbor exchange, contact histories, orientation by history and 8-10 ns central counts for the six nominal 50% ethane cells. |

Lengths are in angstroms, times in ps, densities in g/cm^3 and charges in elementary-charge units. Observed fractions use the 0-1 scale. Differences marked `pp` are percentage points. Empty entries denote undefined values. The central count uses abs(z - z0) < 5 angstroms after minimum-image wrapping about the mass-weighted circular solvent center. Nitrile axes point from nitrile carbon to nitrogen. A dot product below -0.5 defines an antiparallel observation. The reference permutes axes within 4-angstrom height strata at fixed positions.

## Checking processed results

Use Python 3.10 or later with NumPy, pandas and Matplotlib. Run these commands from the repository root.

```sh
python3 analysis/figures_3_4.py
python3 analysis/dimer_energies.py
```

The first script writes two plots and a contrast table to `results/`. It uses unrounded counts and sums for new and continuous contacts in six 0.25-angstrom bins from 4 to 5.5 angstroms. Within each cell the matched estimate weights each shared bin by the smaller count. Across all cells the mean continuous-minus-new contrast changes from 25.48 to 1.01 percentage points. The second script checks frozen pair energies and reports deviations from counterpoise-corrected DFT.

## Preparing a cell

Use a separate working directory for each cell. To repeat the packing step, copy the contents of `md_inputs/packmol/<cell>/` to an empty directory and run `packmol < packmol.inp` there. For example, if that directory is `run/`, use the following commands from the repository root.

```sh
python3 md_inputs/build_data.py I256-2 run/packed.xyz run/initial.data
python3 md_inputs/production.py I run
```

The second command creates 100 numbered inputs without running dynamics. Use `M` for matched cells. The templates distinguish the first block from subsequent blocks. For M, `md_inputs/masters/` records the six independently packed half-layers. The upper and lower layer files supplied in the cell directories already include the translation to 3.5 angstroms beyond the solvent edge. Packmol uses a 1.8-angstrom tolerance. Packing can vary with the software build.

Copy `md_inputs/preparation/<cell>.inp` to the working directory as `prepare.inp`. The original runs used LAMMPS (22 July 2025, Update 4) with GPU, KSPACE and MOLECULE support. In that directory run `lmp -sf gpu -pk gpu 1 -in prepare.inp` and then use the same command with `block_001.inp` through `block_100.inp` in order. Preparation creates the first binary restart. A release data file records the molecular state but cannot replace a binary restart in `read_restart`. Each deposited release structure uses the first saved production frame, reconstructed as whole molecules and centered on the solvent along z. Coordinates have the precision of the saved dump. Velocities and topology come from the corresponding preparation data file. The timestep 400000 in the I-family header is the preparation counter before the production clock was reset to zero. These structures should be used for analysis. To generate a fresh binary restart, start from the packed coordinates as described above.

The model uses geometric Lennard-Jones mixing, harmonic bonds and angles and OPLS torsions. The parameter lineage follows Stevenson, Lunine and Clancy (Science Advances 2015, 1, e1400067) and Jorgensen, Maxwell and Tirado-Rives (JACS 1996, 118, 11225-11236). The mapping to oplsaa4.prm types is 80/82 for methane, 77/82 for ethane and 691/692/84/85/86 for AN types 5-9. Adding 0.10/3 to each negative AN charge gives a neutral molecule to input precision. Only the instantiated model and study inputs are supplied. No upstream libraries or software distributions are included.

After minimization, 5 ps of displacement-limited dynamics and 200 ps of restrained preparation, production uses 94 K NVT dynamics, a 0.5 fs step, 100 fs thermostat damping, 8-angstrom short-range cutoffs and three-dimensional PPPM with a target accuracy of 1e-5. Each 100 ps block reads the preceding restart. The first I block was saved more frequently and subsampled to 1 ps.

## Analyses requiring trajectories

Full MD trajectories are omitted because of their size. Binary restarts and wavefunctions are also omitted. Processed-data checks above run without them. Frame-by-frame reconstruction requires trajectory files. For a rerun, place compressed dumps for blocks 001, 030, 080 and 100 in `trajectories/<cell>/` using `trajectory_NNN.lammpstrj.gz` (M) or `production_NNN.lammpstrj.gz` (I). With all 24 cells and a new output directory, run

```sh
python3 analysis/analyze_trajectories.py --out results/windows
python3 analysis/extract_frames.py
python3 analysis/initial_contacts.py
```

These scripts read the release and 10 ns snapshots and the 2.9-3.0 and 7.9-8.0 ns windows. They require the original atom ordering and molecular IDs. Independent reruns may diverge at the level of individual trajectories. The distance-matched plots use archived bin totals and require no trajectory rerun.

## Electronic calculations

The sets contain 48 AN-AN and 24 AN-solvent geometries. Each directory contains `geometry.xyz`, `AB.inp` (dimer), `A.inp` (real A, ghost B) and `B.inp` (real B, ghost A). Inputs give the actual ORCA 6.1.1 PBE0-D4/def2-TZVPP settings for each frozen neutral singlet. The counterpoise interaction energy in kcal/mol is 627.5094740631 x (E_AB - E_A_ghostB - E_B_ghostA) with all three energies in hartree. Isolated force-field energies include all intermolecular Coulomb terms and unshifted site Lennard-Jones terms below 8 angstroms. These comparisons concern fixed geometries and do not measure liquid free energies.
