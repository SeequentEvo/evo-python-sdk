# Evaluated Column: Fault Blocks on a Downhole Collection

A Jupyter notebook that evaluates a [geological model](https://developer.seequent.com/docs/data-structures/geoscience-objects/schemas/objects/geological-model-meshes/) onto an [downhole collection](https://developer.seequent.com/docs/data-structures/geoscience-objects/schemas/objects/downhole-collection/) object. The result is an **evaluated attribute** (a category attribute, default name `Fault_Block`)
in which each hole gets the name of the
[`geological-model-meshes`](https://developer.seequent.com/docs/data-structures/geoscience-objects/schemas/objects/geological-model-meshes/)
volume (for example a fault block) that its collar is in, or that contains the majority of its length. The attribute is stored on the collar location
(`location.attributes`, one value per hole) and published as a new version of the downhole collection.

The holes are assumed to be **blast holes, which are vertical straight lines**. A hole is therefore fully described by its
collar (X, Y, Z) and its depth (`location.distances`), so the survey path of the downhole collection is not used.

## What it does

1. **Evo login** - choose the Evo instance and workspace.
2. **Downhole collection** - list every `downhole-collection` object in the workspace, pick one, and download its hole IDs,
   collar coordinates (`location.coordinates`) and hole depths (`location.distances`).
3. **Geological model** - list every `geological-model-meshes` object in the workspace, pick one, list its volumes, tick
   the volumes to use and build a closed hull for each one. The number of open edges of each hull is reported.
4. **Evaluated attribute** - name the attribute (default `Fault_Block`), choose the hole rule (collar or majority length,
   with the hole depth column), evaluate the model onto each hole, and publish the attribute to the downhole collection.

## How a hole is evaluated against a volume

1. **Inside the volume.** The collar is tested against each hull with ray casting (the bounding box is only a pre-filter).
2. **Vertical line.** Because blast holes are vertical straight lines, a line cast straight down from the collar follows
   the hole. Collars that are not inside any volume (typically slightly above a sloping top surface) get the
   volume that this line enters first. Untick **Use vertical line** to turn this off.
3. **Majority length** (hole rule **Majority length**, the default when the collection has hole depths; the first depth column
   with a positive value is pre-selected, normally the final depth). The hole is a vertical line from the collar down by its depth. The line is cut where it crosses each
   hull, every piece is tested for inside/outside, and the hole gets the volume that contains the longest part of it.
   This handles holes that cross a dipping fault, for example a collar 1 m on the block 2 side of a fault whose lower
   9 m are in block 3 gets block 3. Holes with no depth, or with no length inside any volume, keep the result of steps
   1-2. The holes that changed are listed in the notebook. With the **Collar** rule, only steps 1-2 are used.

A collar inside several genuinely overlapping volumes gets all their names, separated by `; ` (a category of its own).
Holes that match no volume get a null value.

## What is written to Evo

- An evaluated attribute (a category attribute) in `location.attributes`: a lookup table and one key per hole,
  in the same row order as `location.coordinates`. Unmatched holes are stored as null.
- If an attribute with the same name already exists on the location it is replaced and keeps its `key`; otherwise it is
  added. An attribute `key` is generated for downhole-collection schema 1.2.0 and later, where it is required.
- The object is updated in place, so Evo keeps the previous versions. Nothing else in the object is changed.

## Requirements

- A Seequent account with access to an Evo instance, and the client ID and redirect URL of your Evo Native app
  ([Apps and tokens guide](https://developer.seequent.com/docs/guides/getting-started/apps-and-tokens)). Enter them in the
  login cell of the notebook.
- Write access to the workspace.
- Python packages: `evo-sdk` (with `evo-objects` and `evo-notebooks`), `pandas`, `numpy`, `pyarrow`, `ipywidgets` and
  `pyvista`.

## Limitations

- Only vertical straight holes (blast holes) are supported. Inclined or curved drill holes are not desurveyed, so their
  path through a volume is not taken into account. The majority length rule needs a hole depth greater than zero.
- Only the collar location and depth of each hole are used; downhole intervals in `collections` are not changed.
- Coordinates are not reprojected. A warning is printed if the downhole collection and the model have different
  coordinate reference systems.
