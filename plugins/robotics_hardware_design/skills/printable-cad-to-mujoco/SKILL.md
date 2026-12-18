---
name: printable-cad-to-mujoco
description: >-
  Bridges 3D-printable CAD parts (build123d or binary STL) to physics-ready
  MuJoCo MJCF assets and ManipulationAssetBundle manifests with FDM
  printability checks, concave convex-hull decomposition, and cavity clearance
  probes (check_print_and_export.py). Use only when preparing 3D-printable CAD
  parts for MuJoCo robot simulation. Don't use for standalone CAD/3D-printing
  without MuJoCo, Blender PBR assets (blender-creation), or pure MJCF audits
  (mujoco-audit).
metadata:
  publisher: google
---

# Printable CAD to MuJoCo Bridge ([`check_print_and_export.py`](scripts/check_print_and_export.py))

Converts 3D-printable CAD parts into MuJoCo MJCF assets and typed
`ManipulationAssetBundle` manifests (`bundle.json`) without dropping
printability checks or bridging cavities shut.

## 1. Pluggable CAD Authoring and Pre-Export Verification

1.  **Binary `.stl` already provided:** Skip CAD authoring and skip
    `search_marketplace`; go straight to Step 2.
2.  **CAD/FEA plugin already installed (preferred):** Delegate parametric solid
    modeling, `.step`/native-CAD tessellation (`.step`, `.solidcraft`,
    `.scraft`, `.FCStd`, `.SLDPRT`, `.ipt` → binary `.stl` in `mm`,
    `z_min = 0`), and **pre-export verification** (multi-part B-Rep
    interference and linear insertion paths, native-solid DFM wall/overhang
    checks, and 3D FEA on snap-fit, compliant, or load-bearing parts) to the
    installed CAD/FEA plugin (such as `CAD and Simulation` or any CAD plugin
    matching the prompt or workspace files; ask once if multiple are installed
    and ambiguous). Keep `check_print_and_export.py` strictly for STL-to-MJCF
    packaging, `ManipulationAssetBundle` validation, convex hull decomposition,
    and MuJoCo cavity probes.
3.  **No CAD plugin installed (Marketplace discovery):** When authoring,
    editing, or verifying CAD geometry and `search_marketplace` is available,
    call `search_marketplace(queries=["CAD and Simulation", "cad"],
    kind="plugin")`. If `CAD and Simulation` (or a matching CAD plugin) is
    returned without `installed: true`, recommend it in one sentence, emit
    `<plugin-card catalog-id="<id>"></plugin-card>` on its own line using the
    returned `id` (never hardcode an ID), and pause so the user can install it
    or reply to continue with a local tool (e.g., `"continue with build123d"`
    or `SolidCraft`). Never emit a card for an installed entry (if
    `disabled: true`, ask the user to enable it).
4.  **No-plugin fallback (only if unavailable or declined):** Only when no CAD
    plugin is installed and `search_marketplace` is unavailable (CLI/CI) or the
    user declines (e.g., replies `"continue with build123d"`), use an available
    local parametric B-Rep tool (such as `SolidCraft` / `solidcraft-cli`,
    `FreeCAD`, or `build123d`; if installing `build123d` on Linux/macOS, pin
    `"cadquery-ocp<7.9.4"` to avoid OpenCASCADE wheel ABI mismatches) to export
    binary `.stl` in `mm` with flat base on `z = 0` (plus optional `.step`),
    then continue at Step 2.

## 2. FDM Printability Gate

Audit every STL with [`scripts/check_print_and_export.py`](scripts/check_print_and_export.py)
before simulating or slicing:

-   **Watertight manifold:** Closed mesh with positive volume.
-   **Bed fit:** Fits within `--bed-mm` (default `220,220,220` mm; 90° XY swap
    allowed).
-   **Bed adhesion:** Bottom faces at `z_min` provide `>= 25 mm²` contact area.
-   **Overhangs & clearance:** Unsupported overhangs above the bed steeper than
    `--max-overhang-deg` (default `45°` from vertical, `n_z < -sin(45°)`) stay
    below `5%` of surface area. Allow `0.2–0.3 mm` clearance on mating FDM
    joints.

## 3. Concave Convex Collision Decomposition

MuJoCo builds one convex hull per collision `<mesh>`, bridging troughs, trays,
cups, and fixtures shut unless decomposed.

-   `check_print_and_export.py` checks `(V_hull - V_mesh) / V_mesh` (`> 0.10`
    flags concavity).
-   `coacd` is strongly preferred (pass `--require-coacd` to forbid fallback).
    When `coacd` is absent, the script logs a warning to `stderr` and runs a
    best-effort plane-slicing convex-hull fallback that prioritizes the largest
    hull-volume reduction per added hull.

## 4. `ManipulationAssetBundle` & MJCF Export

`bundle.json` fields: `schema_version` (`"1.0"`), `asset_name` (`snake_case`),
`units` (`"mm"` or `"m"`), `mass_kg` (`> 0`), `print_bed_pose`,
`operational_pose`, `visual_mesh`, non-empty `collision_meshes`, `grasp_sites`,
`functional_tip_sites`, and `clearance_roles`.

Generated MJCF follows `rules/mujoco_asset_standards.md` (from the `robotics-simulation` plugin):
`scale="0.001 0.001 0.001"` for `mm` meshes, non-colliding visual mesh in
`group="2"` (`contype="0" conaffinity="0" mass="0"`), volume-weighted convex
hulls in `group="3"`, affordance `<site>` tags (`grasp_*`, `tip_*`) in
`group="4"`, and no root `<freejoint/>`.

## 5. Run & Verify

Run with `uv run` (or directly with `python3` in an environment where
`trimesh`, `scipy`, and `mujoco` are already installed):

```bash
uv run scripts/check_print_and_export.py \
  --stl part.stl --asset-name multi_bin_tray --mass-kg 0.085 \
  --out-dir /tmp/multi_bin_tray_mjcf \
  --verify-cavity-probe-mm=-35.8,-23.2,15,9 \
  --verify-cavity-probe-mm=30.6,0,15,11 \
  --json-out /tmp/multi_bin_tray_mjcf/report.json
```

Pass one `--verify-cavity-probe-mm=x,y,z,r` per compartment to probe **every**
hollow cavity or multi-bin compartment in a single run (use `=` syntax whenever
a coordinate is negative) and confirm zero initial deep penetration in MuJoCo,
then run the `mujoco-audit` skill (from the `robotics-simulation` plugin) for the 10-scenario physics
audit before printing.

> **Tabletop friction-sweep gotcha:** When sweeping floor friction in MuJoCo,
> set `priority="1"` on the floor `<geom>` (default is `0`). Otherwise MuJoCo
> combines contacts with `max(floor.friction, part.friction)` and silently
> clamps low-friction tests up to the part's friction coefficient. Note that
> `priority="1"` also makes the floor `<geom>` override `condim`, `solref`, and
> `solimp` on floor-part contacts.

For multi-part articulated robot builds, fail-early physical and photo checks,
and hobbyist build packs, continue with
[`hardware-skill-codesign`](../hardware-skill-codesign/SKILL.md) §6.
